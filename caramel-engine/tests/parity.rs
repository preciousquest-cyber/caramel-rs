//! Compare the port with values dumped from the original by tools/make_fixtures.py.
//!
//! These need `weights/` and `tests-data/`, so they're ignored by default:
//! `cargo test --release --workspace -- --ignored`

use anyhow::Result;
use candle_core::{DType, Device, Tensor};
use caramel_core::flow::{guidance_schedule, SCHEDULES};
use caramel_engine::{master, score, Engine, Options};
use caramel_vocoder::StreamState;
use std::{collections::HashMap, path::PathBuf, sync::OnceLock};

struct Fixtures {
    t: HashMap<String, Tensor>,
    meta: serde_json::Value,
    engine: Engine,
}

fn root(p: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join(p)
}

fn fx() -> &'static Fixtures {
    static F: OnceLock<Fixtures> = OnceLock::new();
    F.get_or_init(|| Fixtures {
        t: candle_core::safetensors::load(root("tests-data/reference.safetensors"), &Device::Cpu).unwrap(),
        meta: serde_json::from_slice(&std::fs::read(root("tests-data/reference.json")).unwrap()).unwrap(),
        engine: Engine::load(&root("weights"), &Device::Cpu, DType::F32).unwrap(),
    })
}

impl Fixtures {
    fn vec(&self, k: &str) -> Vec<f32> {
        self.t[k].flatten_all().unwrap().to_vec1().unwrap()
    }

    fn opts(&self) -> Options {
        let s = |k: &str| self.meta[k].as_str().unwrap().to_string();
        let steps = self.meta["steps"].as_u64().unwrap() as usize;
        Options { voice: s("voice"), tone: s("style"), steps, best_of: 1, ..Default::default() }
    }
}

/// Error relative to the size of the reference.
#[track_caller]
fn close(name: &str, got: &[f32], want: &[f32], tol: f64) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    let sq = |i: &mut dyn Iterator<Item = f64>| i.map(|x| x * x).sum::<f64>().sqrt();
    let err = sq(&mut got.iter().zip(want).map(|(a, b)| (a - b) as f64)) / sq(&mut want.iter().map(|x| *x as f64)).max(1e-12);
    println!("{name}: relative error {err:.2e}");
    assert!(err < tol, "{name}: relative error {err:.2e} is over {tol:.0e}");
}

fn flat(t: &Tensor) -> Vec<f32> {
    t.flatten_all().unwrap().to_vec1().unwrap()
}

#[test]
#[ignore]
fn tokenizer() {
    for pair in fx().meta["tokens"].as_array().unwrap() {
        let want: Vec<u32> = pair[1].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
        assert_eq!(fx().engine.tokenizer().encode(pair[0].as_str().unwrap()).unwrap(), want);
    }
}

#[test]
#[ignore]
fn schedules() {
    for (name, ..) in SCHEDULES {
        for n in [7, 16, 60] {
            let (t, w, zero) = guidance_schedule(n, name).unwrap();
            let key = format!("sched.{name}.{n}");
            close(&format!("{key}.t"), &t, &fx().vec(&format!("{key}.t")), 1e-6);
            close(&format!("{key}.w"), &w, &fx().vec(&format!("{key}.w")), 1e-6);
            assert_eq!(zero as f32, fx().vec(&format!("{key}.zero"))[0]);
        }
    }
}

#[test]
#[ignore]
fn prompt_and_time_embedding() {
    let f = fx();
    let (state, cap) = f.engine.prepare(f.meta["text"].as_str().unwrap(), &f.opts()).unwrap();
    assert_eq!(cap as u64, f.meta["cap"].as_u64().unwrap());
    close("lm_h", &flat(&state.lm_h), &f.vec("prefix.lm_h"), 1e-3);
    close("res_h", &flat(&state.res_h), &f.vec("prefix.res_h"), 1e-3);
    let (t, ..) = guidance_schedule(f.opts().steps, "cosine125_180").unwrap();
    let got: Vec<f32> =
        t[..t.len() - 1].iter().flat_map(|&t| flat(&f.engine.model().estimator.time_embedding(t).unwrap())).collect();
    close("time_table", &got, &f.vec("time_table"), 1e-3);
}

/// The whole generation loop from the same noise: same length, same latents.
#[test]
#[ignore]
fn full_generation() {
    let f = fx();
    let takes = f.engine.takes(f.meta["text"].as_str().unwrap(), &f.opts(), Some(f.t["noise"].clone())).unwrap();
    let (got, want) = (&takes[0].latents, &f.t["latents"]);
    println!("frames: got {:?}, want {:?}, stopped {}", got.dims(), want.dims(), takes[0].stopped);
    let n = got.dim(1).unwrap().min(want.dim(1).unwrap()) / 4;
    for i in 0..n {
        let p = |t: &Tensor| flat(&t.narrow(1, i * 4, 4).unwrap());
        close(&format!("patch {i}"), &p(got), &p(want), 0.05);
    }
    assert_eq!(got.dims(), want.dims());
    assert_eq!(takes[0].stopped, !f.meta["capped"].as_bool().unwrap());
}

/// Two takes from the same noise must match each other and a single take.
#[test]
#[ignore]
fn batch_matches_single() {
    let f = fx();
    let text = f.meta["text"].as_str().unwrap();
    let noise = Tensor::cat(&[&f.t["noise"], &f.t["noise"]], 1).unwrap();
    for t in f.engine.takes(text, &Options { best_of: 2, ..f.opts() }, Some(noise)).unwrap() {
        close("batched take", &flat(&t.latents), &f.vec("latents"), 0.05);
    }
}

#[test]
#[ignore]
fn vocoder() {
    let f = fx();
    let lat = &f.t["latents"];
    close("wav", &f.engine.vocoder().decode(lat, None).unwrap(), &f.vec("wav"), 1e-3);
    let mut state = StreamState::default();
    let mut got = Vec::new();
    for i in (0..lat.dim(1).unwrap()).step_by(8) {
        let chunk = lat.narrow(1, i, 8.min(lat.dim(1).unwrap() - i)).unwrap();
        got.extend(f.engine.vocoder().decode(&chunk, Some(&mut state)).unwrap());
    }
    close("streamed wav", &got, &f.vec("wav_stream"), 1e-3);
    close("streamed vs whole", &got, &f.vec("wav"), 1e-3);
}

#[test]
#[ignore]
fn take_scoring() -> Result<()> {
    let f = fx();
    let n = f.meta["scores"].as_array().unwrap().len();
    let cands: Vec<_> = (0..n)
        .map(|i| score::Candidate {
            latents: f.t[&format!("cand{i}.lat")].squeeze(0).unwrap().to_vec2().unwrap(),
            wav: f.vec(&format!("cand{i}.wav")),
            stopped: i != 2,
        })
        .collect();
    let voices = candle_core::safetensors::load(root("weights/voices.safetensors"), &Device::Cpu)?;
    let voice: Vec<f32> = voices[&format!("{}.vec", f.opts().voice)].to_vec1()?;
    for (got, want) in score::scores(&cands, &voice, 48000).iter().zip(f.meta["scores"].as_array().unwrap()) {
        let (got, want) = (got.unwrap(), want.as_f64().unwrap());
        println!("score {got:.6} vs {want:.6}");
        assert!((got - want).abs() < 2e-3);
    }
    assert_eq!(score::best(&cands, &voice, 48000) as u64, f.meta["best"].as_u64().unwrap());
    Ok(())
}

#[test]
#[ignore]
fn mastering() -> Result<()> {
    let f = fx();
    let wav = f.vec("wav");
    let quiet: Vec<f32> = wav.iter().map(|x| x * 0.02).collect();
    close("plain", &master::master(&wav, 48000, false)?, &f.vec("mastered_plain"), 1e-4);
    close("quiet", &master::master(&quiet, 48000, false)?, &f.vec("mastered_quiet"), 1e-4);
    close("spiky", &master::master(&f.vec("spiky"), 48000, false)?, &f.vec("mastered_spiky"), 1e-4);
    close("ffmpeg", &master::master(&wav, 48000, true)?, &f.vec("mastered_ffmpeg"), 1e-2);
    Ok(())
}
