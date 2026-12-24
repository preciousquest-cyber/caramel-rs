//! Flow-matching estimator that turns noise into one patch of audio latents.

use crate::{
    nn::{Linear, RotaryTable},
    transformer::{StackShape, TransformerStack},
    weights::Weights,
};
use anyhow::{bail, Result};
use candle_core::{DType, Tensor};
use std::sync::Arc;

/// Guidance schedules: (name, kind, start, end).
pub const SCHEDULES: [(&str, &str, f64, f64); 4] = [
    ("cosine125_180", "cosine", 1.25, 1.80),
    ("cosine130_185", "cosine", 1.30, 1.85),
    ("linear120_185", "linear", 1.20, 1.85),
    ("flat125", "flat", 1.25, 1.25),
];

/// Times (1 down to 0), guidance weights, and how many leading steps to skip.
pub fn guidance_schedule(steps: usize, name: &str) -> Result<(Vec<f32>, Vec<f32>, usize)> {
    let Some(&(_, kind, lo, hi)) = SCHEDULES.iter().find(|s| s.0 == name) else {
        bail!("unknown schedule {name:?}");
    };
    if steps < 2 {
        bail!("steps must be at least 2");
    }
    let t = (0..=steps)
        .map(|i| {
            let t = 1.0 - i as f64 / steps as f64;
            (t + (std::f64::consts::FRAC_PI_2 * t).cos() - 1.0 + t) as f32
        })
        .collect();
    let zero = (((steps + 1) as f64 * 0.04) as usize).max(1);
    let mut w = vec![0.0; zero];
    for i in 0..steps - zero {
        let u = i as f64 / (steps - zero).saturating_sub(1).max(1) as f64;
        let u = match kind {
            "cosine" => (1.0 - (std::f64::consts::PI * u).cos()) / 2.0,
            "flat" => 0.0,
            _ => u,
        };
        w.push((lo + (hi - lo) * u) as f32);
    }
    Ok((t, w, zero))
}

struct TimeMlp(Linear, Linear);

impl TimeMlp {
    fn load(ws: &Weights, p: &str, h: usize) -> Result<Self> {
        Ok(Self(
            Linear::load(ws, &format!("{p}.linear_1"), h, h, true)?,
            Linear::load(ws, &format!("{p}.linear_2"), h, h, true)?,
        ))
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        self.1.forward(&self.0.forward(x)?.silu()?)
    }
}

/// Everything about a sampling run that doesn't depend on the audio.
pub struct FlowPlan {
    /// (time embedding `[1, 1, H]`, guidance weight, step size)
    steps: Vec<(Tensor, f64, f64)>,
}

pub struct FlowEstimator {
    hidden: usize,
    in_proj: Linear,
    cond_proj: Linear,
    out_proj: Linear,
    time: TimeMlp,
    delta: TimeMlp,
    decoder: TransformerStack,
    dtype: DType,
    device: candle_core::Device,
}

impl FlowEstimator {
    pub fn load(ws: &Weights, p: &str, s: StackShape, feat: usize, rope: Arc<RotaryTable>) -> Result<Self> {
        let h = s.hidden;
        Ok(Self {
            hidden: h,
            in_proj: Linear::load(ws, &format!("{p}.in_proj"), feat, h, true)?,
            cond_proj: Linear::load(ws, &format!("{p}.cond_proj"), feat, h, true)?,
            out_proj: Linear::load(ws, &format!("{p}.out_proj"), h, feat, true)?,
            time: TimeMlp::load(ws, &format!("{p}.time_mlp"), h)?,
            delta: TimeMlp::load(ws, &format!("{p}.delta_time_mlp"), h)?,
            decoder: TransformerStack::load(ws, &format!("{p}.decoder"), s, Some(rope))?,
            dtype: ws.dtype(),
            device: ws.device().clone(),
        })
    }

    fn sin_emb(&self, t: f32) -> candle_core::Result<Tensor> {
        let half = self.hidden / 2;
        let step = (10000f64.ln() / (half - 1) as f64) as f32;
        let angles: Vec<f32> = (0..half).map(|i| 1000.0 * t * (i as f32 * -step).exp()).collect();
        let v: Vec<f32> = angles.iter().map(|a| a.sin()).chain(angles.iter().map(|a| a.cos())).collect();
        Tensor::from_vec(v, (1, self.hidden), &self.device)?.to_dtype(self.dtype)
    }

    pub fn time_embedding(&self, t: f32) -> candle_core::Result<Tensor> {
        (self.time.forward(&self.sin_emb(t)?)? + self.delta.forward(&self.sin_emb(0.0)?)?)?.unsqueeze(1)
    }

    pub fn plan(&self, steps: usize, schedule: &str) -> Result<FlowPlan> {
        let (t, w, zero) = guidance_schedule(steps, schedule)?;
        let steps = (zero..steps)
            .map(|j| Ok((self.time_embedding(t[j])?, w[j] as f64, (t[j] - t[j + 1]) as f64)))
            .collect::<Result<_>>()?;
        Ok(FlowPlan { steps })
    }

    /// `noise` and `prev` (the previous patch) are `[B, P, F]`; `mu` is `[B, 2, H]`.
    pub fn sample(&self, plan: &FlowPlan, noise: &Tensor, mu: &Tensor, prev: &Tensor) -> candle_core::Result<Tensor> {
        let (b, p, _) = noise.dims3()?;
        // First half of the batch is conditioned on the text, second half isn't.
        let mu = Tensor::cat(&[mu, &mu.zeros_like()?], 0)?;
        let cond = self.cond_proj.forward(prev)?;
        let cond = Tensor::cat(&[&cond, &cond], 0)?;
        let skip = mu.dim(1)? + 1 + cond.dim(1)?;
        let mut x = noise.clone();
        for (t_emb, w, dt) in &plan.steps {
            let xp = self.in_proj.forward(&x)?;
            let t_emb = t_emb.broadcast_as((2 * b, 1, self.hidden))?;
            let seq = Tensor::cat(&[&mu, &t_emb, &cond, &Tensor::cat(&[&xp, &xp], 0)?], 1)?;
            let vel = self.out_proj.forward(&self.decoder.forward(&seq)?.narrow(1, skip, p)?.contiguous()?)?;
            let vel = vel.to_dtype(DType::F32)?;
            let (pos, neg) = (vel.narrow(0, 0, b)?, vel.narrow(0, b, b)?);
            // Scale the unconditioned estimate onto the conditioned one before guiding.
            let dot = (&pos * &neg)?.sum_keepdim((1, 2))?;
            let scale = (dot / (neg.sqr()?.sum_keepdim((1, 2))? + 1e-8)?)?;
            let base = neg.broadcast_mul(&scale)?;
            let guided = (&base + ((&pos - &base)? * *w)?)?;
            x = (x - (guided * *dt)?.to_dtype(self.dtype)?)?;
        }
        Ok(x)
    }
}
