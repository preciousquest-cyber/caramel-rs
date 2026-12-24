//! Loudness mastering: tone shaping, then -16 LUFS with a smooth peak limiter.

use crate::dsp::{highpass, loudness, Biquad};
use anyhow::{ensure, Context, Result};
use std::{
    io::Write,
    process::{Command, Stdio},
};

const TARGET_LUFS: f64 = -16.0;

/// `opus` also passes the audio through an Opus encode and decode with ffmpeg, as the reference
/// does. It's skipped when ffmpeg isn't installed.
pub fn master(audio: &[f32], rate: usize, opus: bool) -> Result<Vec<f32>> {
    let mut y: Vec<f64> = audio.iter().map(|&x| x as f64).collect();
    if peak(&y) < 0.001 {
        return Ok(audio.to_vec());
    }
    let fs = rate as f64;
    highpass(72.0, fs).run(&mut y);
    // +1 dB of presence at 2.7 kHz, Q = 0.8.
    let w = 2.0 * std::f64::consts::PI * 2700.0 / fs;
    let (a, alpha, mid) = (10f64.powf(1.0 / 40.0), w.sin() / 1.6, -2.0 * w.cos());
    Biquad::new([1.0 + alpha * a, mid, 1.0 - alpha * a], [1.0 + alpha / a, mid, 1.0 - alpha / a]).run(&mut y);
    if opus && has_ffmpeg() {
        y = opus_round_trip(&y, rate)?;
    }
    Ok(level(&y, rate).into_iter().map(|x| x as f32).collect())
}

fn peak(x: &[f64]) -> f64 {
    x.iter().fold(0.0, |m, v| m.max(v.abs()))
}

fn has_ffmpeg() -> bool {
    Command::new("ffmpeg").arg("-version").stdout(Stdio::null()).stderr(Stdio::null()).status().is_ok_and(|s| s.success())
}

fn ffmpeg(args: &[&str], input: Vec<u8>) -> Result<Vec<u8>> {
    let mut child = Command::new("ffmpeg")
        .args(["-nostdin", "-hide_banner", "-loglevel", "error"])
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .context("starting ffmpeg")?;
    let mut stdin = child.stdin.take().context("ffmpeg stdin")?;
    // Write from another thread so neither side blocks on a full pipe.
    let writer = std::thread::spawn(move || stdin.write_all(&input));
    let out = child.wait_with_output()?;
    ensure!(out.status.success(), "ffmpeg failed: {}", out.status);
    writer.join().ok().context("ffmpeg writer panicked")??;
    Ok(out.stdout)
}

fn opus_round_trip(y: &[f64], rate: usize) -> Result<Vec<f64>> {
    let scale = (0.80 / peak(y).max(1e-9)).min(1.0);
    let raw: Vec<u8> = y.iter().flat_map(|v| ((v * scale) as f32).to_le_bytes()).collect();
    let rate = rate.to_string();
    let ogg = ffmpeg(
        &[
            "-f", "f32le", "-ar", &rate, "-ac", "1", "-i", "-", "-c:a", "libopus", "-application", "voip", "-b:a", "48k",
            "-frame_duration", "20", "-vbr", "on", "-f", "ogg", "-",
        ],
        raw,
    )?;
    let pcm = ffmpeg(&["-f", "ogg", "-c:a", "libopus", "-i", "-", "-f", "f32le", "-ar", &rate, "-ac", "1", "-"], ogg)?;
    let samples = pcm.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b) as f64 / scale);
    Ok(samples.take(y.len()).collect())
}

fn level(y: &[f64], rate: usize) -> Vec<f64> {
    let measure = |x: &[f64]| {
        let mut padded = x.to_vec();
        padded.resize(x.len().max((rate as f64 * 0.4).round() as usize), 0.0);
        loudness(&padded, rate as f64)
    };
    let before = measure(y);
    let audible = before.is_finite() && before > -55.0;
    let mut gain = if audible { (TARGET_LUFS - before).min(24.0) } else { 0.0 };
    let size = rate / 1000;
    let peaks: Vec<f64> = y.chunks(size).map(peak).collect();
    let ceiling = 10f64.powf(-1.35 / 20.0);
    let mut out = Vec::new();
    for _ in 0..3 {
        let factor = 10f64.powf(gain / 20.0);
        let trim: Vec<f64> = peaks.iter().map(|p| (20.0 * (ceiling / (p * factor).max(1e-9)).log10()).min(0.0)).collect();
        if trim.iter().any(|t| *t < 0.0) {
            let env = smooth(&hold_minimum(&trim));
            out = y
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    let (j, frac) = (i / size, (i % size) as f64 / size as f64);
                    let next = env[(j + 1).min(env.len() - 1)];
                    v * 10f64.powf((gain + env[j] + (next - env[j]) * frac) / 20.0)
                })
                .collect();
        } else {
            out = y.iter().map(|v| v * factor).collect();
        }
        let after = measure(&out);
        if !after.is_finite() || !audible || gain >= 24.0 || TARGET_LUFS - after < 0.06 {
            break;
        }
        gain = (gain + TARGET_LUFS - after).min(24.0);
    }
    let p = peak(&out);
    if p > ceiling {
        out.iter_mut().for_each(|v| *v *= ceiling / p);
    }
    out
}

fn at(x: &[f64], i: isize) -> f64 {
    x[i.clamp(0, x.len() as isize - 1) as usize]
}

/// Lowest value from 32 ms before to 12 ms after each point.
fn hold_minimum(x: &[f64]) -> Vec<f64> {
    (0..x.len() as isize).map(|i| (i - 32..=i + 12).map(|j| at(x, j)).fold(f64::INFINITY, f64::min)).collect()
}

/// Gaussian blur, sigma 4, radius 10.
fn smooth(x: &[f64]) -> Vec<f64> {
    let k: Vec<f64> = (-10..=10).map(|i| (-0.5 * (i * i) as f64 / 16.0).exp()).collect();
    let sum: f64 = k.iter().sum();
    (0..x.len() as isize).map(|i| k.iter().zip(i - 10..).map(|(w, j)| w * at(x, j)).sum::<f64>() / sum).collect()
}
