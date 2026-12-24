//! Pick the cleanest take: clear voice, quiet pauses, right speaker, typical length.

use crate::dsp::{bandpass3, median, percentile};
use rustfft::{num_complex::Complex, FftPlanner};

pub struct Candidate {
    /// One row per latent frame.
    pub latents: Vec<Vec<f32>>,
    pub wav: Vec<f32>,
    pub stopped: bool,
}

pub fn best(cands: &[Candidate], voice: &[f32], rate: usize) -> usize {
    if cands.len() < 2 {
        return 0;
    }
    let mut best = (0, -1e9);
    for (i, s) in scores(cands, voice, rate).into_iter().enumerate() {
        if s.is_some_and(|s| s > best.1) {
            best = (i, s.unwrap_or_default());
        }
    }
    best.0
}

/// A score per take, or `None` if it's too short to judge.
pub fn scores(cands: &[Candidate], voice: &[f32], rate: usize) -> Vec<Option<f64>> {
    let secs = |c: &Candidate| c.wav.len() as f64 / rate as f64;
    let mut durs: Vec<f64> = cands.iter().filter(|c| c.stopped).map(secs).collect();
    if durs.is_empty() {
        durs = cands.iter().map(secs).collect();
    }
    let typical = median(&durs);
    cands
        .iter()
        .map(|c| {
            if c.wav.len() < rate * 30 / 1000 * 4 {
                return None;
            }
            let (clarity, fry) = harmonics(&c.wav, rate);
            let murmur = (pause_noise(&c.wav, rate) - 0.03).max(0.0);
            let off = (secs(c) - typical).abs() / typical.max(1.0);
            let unfinished = if c.stopped { 0.0 } else { 3.5 };
            Some(2.6 * clarity - 2.2 * fry - 3.5 * murmur + 1.6 * similarity(&c.latents, voice) - 2.2 * off - unfinished)
        })
        .collect()
}

/// Band-passed 30 ms frames every 10 ms, and the RMS of each.
fn frames(wav: &[f32], lo: f64, rate: usize) -> (Vec<f64>, Vec<f64>) {
    let mut x: Vec<f64> = wav.iter().map(|&v| v as f64).collect();
    for s in bandpass3(lo, 3400.0, rate as f64) {
        s.run(&mut x);
    }
    let (win, hop) = (rate * 30 / 1000, rate / 100);
    let rms = x.windows(win).step_by(hop).map(|f| (f.iter().map(|v| v * v).sum::<f64>() / win as f64).sqrt()).collect();
    (x, rms)
}

/// Median autocorrelation peak of the voiced frames, and the share that are creaky (below 79 Hz).
fn harmonics(wav: &[f32], rate: usize) -> (f64, f64) {
    const N: usize = 4096;
    let (win, hop) = (rate * 30 / 1000, rate / 100);
    let (lo, hi, creak) = (rate / 400, rate / 65, rate / 79);
    let (x, rms) = frames(wav, 80.0, rate);
    let threshold = (0.25 * (percentile(&rms, 90.0) + 1e-8)).max(0.012);
    let mut planner = FftPlanner::new();
    let (fft, ifft) = (planner.plan_fft_forward(N), planner.plan_fft_inverse(N));
    let (mut peaks, mut creaky) = (Vec::new(), 0usize);
    for (i, _) in rms.iter().enumerate().filter(|(_, r)| **r > threshold) {
        let f = &x[i * hop..i * hop + win];
        let mean = f.iter().sum::<f64>() / win as f64;
        let mut buf = vec![Complex::new(0.0, 0.0); N];
        buf.iter_mut().zip(f).for_each(|(b, v)| b.re = v - mean);
        fft.process(&mut buf);
        buf.iter_mut().for_each(|b| *b = Complex::new(b.norm_sqr() / N as f64, 0.0));
        ifft.process(&mut buf);
        let e0 = buf[0].re + 1e-8;
        let (mut lag, mut top) = (lo, f64::NEG_INFINITY);
        for (j, b) in buf.iter().enumerate().take(hi).skip(lo) {
            if b.re / e0 > top {
                (lag, top) = (j, b.re / e0);
            }
        }
        peaks.push(top);
        creaky += (lag > creak) as usize;
    }
    if peaks.len() < 4 {
        return (0.0, 1.0);
    }
    (median(&peaks), creaky as f64 / peaks.len() as f64)
}

/// How loud the quiet parts are compared with the loud parts.
fn pause_noise(wav: &[f32], rate: usize) -> f64 {
    let (_, rms) = frames(wav, 150.0, rate);
    let inner = if rms.len() > 40 { &rms[15..rms.len() - 15] } else { &rms[..] };
    let cut = percentile(inner, 35.0);
    let quiet: Vec<f64> = inner.iter().copied().filter(|r| *r <= cut).collect();
    if quiet.is_empty() {
        return 0.0;
    }
    percentile(&quiet, 75.0) / (percentile(inner, 90.0) + 1e-8)
}

/// Cosine similarity between the take's average latent and the voice's.
fn similarity(latents: &[Vec<f32>], voice: &[f32]) -> f64 {
    let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
    let rows: Vec<Vec<f64>> = latents.iter().map(|r| r.iter().map(|&x| x as f64).collect()).collect();
    let norms: Vec<f64> = rows.iter().map(|r| norm(r)).collect();
    let cut = if rows.len() > 4 { percentile(&norms, 25.0) } else { f64::NEG_INFINITY };
    let mut mean = vec![0.0; voice.len()];
    let mut n = 0.0;
    for (r, _) in rows.iter().zip(&norms).filter(|(_, x)| **x >= cut) {
        mean.iter_mut().zip(r).for_each(|(m, v)| *m += v);
        n += 1.0;
    }
    mean.iter_mut().for_each(|m| *m /= n);
    let voice: Vec<f64> = voice.iter().map(|&x| x as f64).collect();
    let dot: f64 = mean.iter().zip(&voice).map(|(a, b)| a * b).sum();
    dot / (norm(&voice) + 1e-8) / (norm(&mean) + 1e-8)
}
