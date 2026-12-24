//! Caramel-2 text to speech: load the model once, then generate or stream.

pub mod dsp;
pub mod master;
pub mod score;

use anyhow::{bail, ensure, Context, Result};
use candle_core::{DType, Device, Tensor};
use caramel_core::{flow::FlowPlan, tokenizer::AUDIO_START_ID, AcousticModel, CaramelTokenizer, ModelConfig, State, Voice, Weights};
use caramel_vocoder::{StreamState, Vocoder};
use rand_chacha::{rand_core::SeedableRng, ChaCha8Rng};
use rand_distr::{Distribution, StandardNormal};
use std::path::{Path, PathBuf};

pub use caramel_core::flow::SCHEDULES;

pub const VOICES: [&str; 2] = ["caramel-2-female", "caramel-2-male"];

/// Tones: (name, description given to the model).
pub const TONES: [(&str, &str); 6] = [
    ("normal", ""),
    ("thinking", "thoughtful and warm, speaking clearly with little pauses"),
    ("happy", "warm, smiling, cheerful tone"),
    ("excited", "joyful, warm and animated, speaking clearly at an easy pace"),
    ("serious", "serious, lower pitched, slow and restrained"),
    ("shout", "shouting loudly, projecting the voice over a long distance"),
];

#[derive(Debug, Clone)]
pub struct Options {
    pub voice: String,
    pub tone: String,
    pub schedule: String,
    pub seed: u64,
    /// Flow steps per patch. More is slower.
    pub steps: usize,
    /// How many takes to make (1 to 4) before keeping the cleanest.
    pub best_of: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            voice: VOICES[0].into(),
            tone: "normal".into(),
            schedule: "cosine125_180".into(),
            seed: 697,
            steps: 16,
            best_of: 4,
        }
    }
}

/// One take, before mastering.
pub struct Take {
    /// `[1, frames, features]`
    pub latents: Tensor,
    /// False if it ran into the length limit instead of finishing.
    pub stopped: bool,
}

pub struct Speech {
    pub samples: Vec<f32>,
    pub sample_rate: usize,
    /// False if the kept take was cut off by the length limit.
    pub stopped: bool,
}

pub struct Engine {
    cfg: ModelConfig,
    tokenizer: CaramelTokenizer,
    voices: Vec<(String, Voice)>,
    model: AcousticModel,
    vocoder: Vocoder,
    device: Device,
    dtype: DType,
}

enum Noise {
    Seeded(Vec<ChaCha8Rng>),
    /// `[patches, B, P, F]`
    Fixed(Tensor),
}

/// Generates patches of latents one at a time.
struct Patches<'a> {
    engine: &'a Engine,
    state: State,
    plan: FlowPlan,
    noise: Noise,
    prev: Tensor,
    batch: usize,
    index: usize,
    cap: usize,
}

impl Patches<'_> {
    /// The next patch `[B, P, F]`, and whether each take ends with it.
    fn next(&mut self) -> Result<Option<(Tensor, Vec<bool>)>> {
        if self.index >= self.cap {
            return Ok(None);
        }
        let e = self.engine;
        if self.index > 0 {
            e.model.advance(&mut self.state, &self.prev)?;
        }
        let (p, f) = (e.cfg.patch_size, e.cfg.feat_dim);
        let noise = match &mut self.noise {
            Noise::Seeded(rngs) => {
                let v: Vec<f32> =
                    rngs.iter_mut().flat_map(|r| StandardNormal.sample_iter(r).take(p * f).collect::<Vec<f32>>()).collect();
                Tensor::from_vec(v, (self.batch, p, f), &e.device)?
            }
            Noise::Fixed(t) => t.get(self.index)?.to_device(&e.device)?,
        }
        .to_dtype(e.dtype)?;
        let mu = e.model.flow_condition(&self.state)?;
        let patch = e.model.estimator.sample(&self.plan, &noise, &mu, &self.prev)?;
        let stops = if self.index > 2 { e.model.should_stop(&self.state)? } else { vec![false; self.batch] };
        self.prev = patch.clone();
        self.index += 1;
        Ok(Some((patch, stops)))
    }
}

impl Engine {
    /// Load `config.json`, `tokenizer.json` and the three safetensors files from `dir`.
    pub fn load(dir: &Path, device: &Device, dtype: DType) -> Result<Self> {
        let cfg = ModelConfig::load(&dir.join("config.json"))?;
        let tokenizer = CaramelTokenizer::load(&dir.join("tokenizer.json"))?;
        let ws = Weights::load(&dir.join("voices.safetensors"), device, dtype)?;
        let voices = VOICES.iter().map(|v| Ok((v.to_string(), Voice::load(&ws, v)?))).collect::<Result<_>>()?;
        let model = AcousticModel::load(&cfg, &dir.join("model.safetensors"), device, dtype)?;
        let vocoder = Vocoder::load(&dir.join("vocoder.safetensors"), &cfg.vocoder_rates, device)?;
        Ok(Self { cfg, tokenizer, voices, model, vocoder, device: device.clone(), dtype })
    }

    pub fn sample_rate(&self) -> usize {
        self.cfg.sample_rate
    }

    pub fn tokenizer(&self) -> &CaramelTokenizer {
        &self.tokenizer
    }

    pub fn model(&self) -> &AcousticModel {
        &self.model
    }

    pub fn vocoder(&self) -> &Vocoder {
        &self.vocoder
    }

    fn voice(&self, name: &str) -> Result<&Voice> {
        let found = self.voices.iter().find(|v| v.0 == name);
        found.map(|v| &v.1).with_context(|| format!("unknown voice {name:?}, choose from: {}", VOICES.join(", ")))
    }

    /// Token ids for the prompt, the model state after it, and the patch limit.
    pub fn prepare(&self, text: &str, opts: &Options) -> Result<(State, usize)> {
        let voice = self.voice(&opts.voice)?;
        let Some((_, tone)) = TONES.iter().find(|t| t.0 == opts.tone) else {
            bail!("unknown tone {:?}, choose from: {}", opts.tone, TONES.map(|t| t.0).join(", "));
        };
        ensure!(!text.trim().is_empty(), "there is no text to speak");
        let prompt = if tone.is_empty() { text.to_string() } else { format!("({tone}){text}") };
        let mut ids = self.tokenizer.encode(&prompt)?;
        ids.push(AUDIO_START_ID);
        let prefix = voice.prefix_len()? + ids.len();
        ensure!(prefix + 2 < self.cfg.max_length, "the text is too long ({} tokens); split it up", ids.len());
        let cap = (6 * (ids.len() - 1) + 10).min(4096).min(self.cfg.max_length - prefix - 1);
        Ok((self.model.prefill(&ids, voice, cap)?, cap))
    }

    fn patches(&self, text: &str, opts: &Options, batch: usize, noise: Option<Tensor>) -> Result<Patches<'_>> {
        let plan = self.model.estimator.plan(opts.steps, &opts.schedule)?;
        let (state, cap) = self.prepare(text, opts)?;
        let state = if batch > 1 { state.repeat(batch)? } else { state };
        let noise = match noise {
            Some(t) => Noise::Fixed(t),
            None => Noise::Seeded((0..batch as u64).map(|k| ChaCha8Rng::seed_from_u64(opts.seed.wrapping_add(k))).collect()),
        };
        let prev = Tensor::zeros((batch, self.cfg.patch_size, self.cfg.feat_dim), self.dtype, &self.device)?;
        Ok(Patches { engine: self, state, plan, noise, prev, batch, index: 0, cap })
    }

    /// Generate `opts.best_of` takes together. `noise` (`[patches, takes, P, F]`) replaces the seed.
    pub fn takes(&self, text: &str, opts: &Options, noise: Option<Tensor>) -> Result<Vec<Take>> {
        let b = opts.best_of;
        ensure!((1..=4).contains(&b), "best-of must be between 1 and 4");
        let mut patches = self.patches(text, opts, b, noise)?;
        let cap = patches.cap;
        let mut seqs = vec![Vec::new(); b];
        let mut done = vec![false; b];
        let mut finished: Vec<f64> = Vec::new();
        let mut limit = cap;
        while let Some((patch, stops)) = patches.next()? {
            for k in 0..b {
                if !done[k] {
                    seqs[k].push(patch.narrow(0, k, 1)?);
                    if stops[k] {
                        done[k] = true;
                        finished.push(patches.index as f64);
                    }
                }
            }
            // Once half the takes are finished, don't wait long for the stragglers.
            if finished.len() >= b.div_ceil(2) {
                limit = cap.min((dsp::median(&finished) * 1.35) as usize + 4);
            }
            if done.iter().all(|d| *d) || patches.index >= limit {
                break;
            }
        }
        seqs.iter().zip(done).map(|(s, stopped)| Ok(Take { latents: Tensor::cat(s, 1)?, stopped })).collect()
    }

    /// Generate speech: several takes, the cleanest one kept and mastered.
    pub fn generate(&self, text: &str, opts: &Options) -> Result<Speech> {
        let mut cands = Vec::new();
        for take in self.takes(text, opts, None)? {
            let wav = self.vocoder.decode(&take.latents, None)?;
            let latents = take.latents.squeeze(0)?.to_dtype(DType::F32)?.to_vec2()?;
            cands.push(score::Candidate { latents, wav, stopped: take.stopped });
        }
        let best = score::best(&cands, &self.voice(&opts.voice)?.vec, self.cfg.sample_rate);
        let samples = master::master(&cands[best].wav, self.cfg.sample_rate, true)?;
        Ok(Speech { samples, sample_rate: self.cfg.sample_rate, stopped: cands[best].stopped })
    }

    /// Generate one take, passing audio to `sink` every 320 ms as it's made. No mastering.
    /// The sink returns false to stop early.
    pub fn stream(&self, text: &str, opts: &Options, mut sink: impl FnMut(&[f32]) -> Result<bool>) -> Result<()> {
        let mut patches = self.patches(text, opts, 1, None)?;
        let mut state = StreamState::default();
        let mut pending = Vec::new();
        while let Some((patch, stops)) = patches.next()? {
            pending.push(patch);
            if pending.len() == 2 || stops[0] {
                let audio = self.vocoder.decode(&Tensor::cat(&pending, 1)?, Some(&mut state))?;
                pending.clear();
                if !sink(&audio)? || stops[0] {
                    return Ok(());
                }
            }
        }
        if !pending.is_empty() {
            sink(&self.vocoder.decode(&Tensor::cat(&pending, 1)?, Some(&mut state))?)?;
        }
        Ok(())
    }
}

/// Write mono 24-bit WAV, creating the folder if needed.
pub fn save_wav(path: &Path, samples: &[f32], sample_rate: usize) -> Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: sample_rate as u32,
        bits_per_sample: 24,
        sample_format: hound::SampleFormat::Int,
    };
    let mut w = hound::WavWriter::create(path, spec).with_context(|| format!("writing {}", path.display()))?;
    for &s in samples {
        w.write_sample((s as f64 * 8388608.0).round().clamp(-8388608.0, 8388607.0) as i32)?;
    }
    Ok(w.finalize()?)
}

/// Where to save: a bare name goes in `generations/`, no name gets a timestamp.
pub fn output_path(output: Option<&Path>, voice: &str) -> PathBuf {
    let dir = Path::new("generations");
    match output {
        Some(p) => {
            let mut p = p.to_path_buf();
            if !p.extension().is_some_and(|e| e.eq_ignore_ascii_case("wav")) {
                let mut s = p.into_os_string();
                s.push(".wav");
                p = s.into();
            }
            if p.components().count() == 1 { dir.join(p) } else { p }
        }
        None => {
            let base = format!("{voice}_{}", chrono::Local::now().format("%Y%m%d_%H%M%S"));
            let mut path = dir.join(format!("{base}.wav"));
            let mut n = 2;
            while path.exists() {
                path = dir.join(format!("{base}_{n}.wav"));
                n += 1;
            }
            path
        }
    }
}
