//! Small layers with the reference model's numerics: norms, softmax and RoPE run in f32.

use crate::{config::BackboneConfig, weights::Weights};
use candle_core::{DType, Device, Result, Tensor, D};

pub struct Linear {
    w: Tensor,
    b: Option<Tensor>,
}

impl Linear {
    pub fn load(ws: &Weights, name: &str, input: usize, output: usize, bias: bool) -> anyhow::Result<Self> {
        let w = ws.take(&format!("{name}.weight"), &[output, input])?;
        let b = if bias { Some(ws.take(&format!("{name}.bias"), &[output])?) } else { None };
        Self::new(w, b)
    }

    pub fn new(w: Tensor, b: Option<Tensor>) -> anyhow::Result<Self> {
        Ok(Self { w: w.t()?.contiguous()?, b })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        // Flatten the leading dimensions so this is always one plain matrix product.
        let mut dims = x.dims().to_vec();
        let input = dims.pop().unwrap_or(1);
        let y = x.reshape(((), input))?.matmul(&self.w)?;
        let y = match &self.b {
            Some(b) => y.broadcast_add(b)?,
            None => y,
        };
        dims.push(self.w.dim(1)?);
        y.reshape(dims)
    }
}

pub struct RmsNorm {
    w: Tensor,
    eps: f64,
}

impl RmsNorm {
    pub fn load(ws: &Weights, name: &str, dim: usize, eps: f64) -> anyhow::Result<Self> {
        Ok(Self { w: ws.take(&format!("{name}.weight"), &[dim])?.to_dtype(DType::F32)?, eps })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let f = x.to_dtype(DType::F32)?;
        let rms = (f.sqr()?.mean_keepdim(D::Minus1)? + self.eps)?.sqrt()?;
        f.broadcast_div(&rms)?.broadcast_mul(&self.w)?.to_dtype(x.dtype())
    }
}

/// Softmax over the last dimension, in f32.
pub fn softmax(x: &Tensor) -> Result<Tensor> {
    let x = x.to_dtype(DType::F32)?;
    let e = x.broadcast_sub(&x.max_keepdim(D::Minus1)?)?.exp()?;
    e.broadcast_div(&e.sum_keepdim(D::Minus1)?)
}

/// Precomputed rotary angles, `[positions, head_dim]`.
pub struct RotaryTable {
    cos: Tensor,
    sin: Tensor,
}

impl RotaryTable {
    pub fn new(b: &BackboneConfig, head_dim: usize, len: usize, device: &Device) -> Result<Self> {
        let scale = b.max_pos as f64 / b.rope_orig_max_pos as f64;
        let factor = (1.0 + scale.ln() / (b.rope_orig_max_pos as f64).ln()).sqrt() as f32;
        let ext = if b.max_pos > b.rope_orig_max_pos { &b.rope_long_factor } else { &b.rope_short_factor };
        let half = head_dim / 2;
        if ext.len() != half {
            candle_core::bail!("expected {half} rope factors, got {}", ext.len());
        }
        let inv: Vec<f32> = (0..half).map(|i| 1.0 / b.rope_theta.powf((2 * i) as f32 / head_dim as f32)).collect();
        let (mut cos, mut sin) = (Vec::with_capacity(len * head_dim), Vec::with_capacity(len * head_dim));
        for pos in 0..len {
            let angles: Vec<f32> = (0..half).map(|i| pos as f32 * (1.0 / ext[i]) * inv[i]).collect();
            // The angles repeat as two whole halves, not as interleaved pairs.
            for _ in 0..2 {
                cos.extend(angles.iter().map(|a| a.cos() * factor));
                sin.extend(angles.iter().map(|a| a.sin() * factor));
            }
        }
        Ok(Self {
            cos: Tensor::from_vec(cos, (len, head_dim), device)?,
            sin: Tensor::from_vec(sin, (len, head_dim), device)?,
        })
    }

    pub fn slice(&self, offset: usize, len: usize) -> Result<(Tensor, Tensor)> {
        Ok((self.cos.narrow(0, offset, len)?, self.sin.narrow(0, offset, len)?))
    }
}

/// Rotate `x: [B, heads, L, D]`.
pub fn apply_rope(x: &Tensor, (cos, sin): &(Tensor, Tensor)) -> Result<Tensor> {
    let f = x.to_dtype(DType::F32)?;
    let half = f.dim(D::Minus1)? / 2;
    let rotated = Tensor::cat(&[f.narrow(D::Minus1, half, half)?.neg()?, f.narrow(D::Minus1, 0, half)?], D::Minus1)?;
    (f.broadcast_mul(cos)? + rotated.broadcast_mul(sin)?)?.to_dtype(x.dtype())
}
