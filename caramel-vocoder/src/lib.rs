//! Caramel-2 vocoder: latents to 48 kHz audio, all in f32.
//!
//! Tensors are `[B, C, L]`. The depthwise and transposed convolutions are written as sums and
//! matrix products, which are far faster here than Candle's general convolutions.

use anyhow::{ensure, Result};
use candle_core::{DType, Device, Tensor};
use caramel_core::Weights;
use std::{collections::HashMap, path::Path};

const KERNEL: usize = 7;

/// Audio history carried between chunks when streaming.
#[derive(Default)]
pub struct StreamState(HashMap<String, Tensor>);

/// x + sin(ax)^2 / a
struct Snake {
    a: Tensor,
    inv: Tensor,
}

impl Snake {
    fn load(ws: &Weights, name: &str) -> Result<Self> {
        let a = channels(ws, name)?;
        Ok(Self { inv: (&a + 1e-9)?.recip()?, a })
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        x + x.broadcast_mul(&self.a)?.sin()?.sqr()?.broadcast_mul(&self.inv)?
    }
}

/// Any per-channel weight, as `[1, C, 1]`.
fn channels(ws: &Weights, name: &str) -> Result<Tensor> {
    let t = ws.take_any(name)?;
    let n = t.elem_count();
    ensure!(t.dims().iter().filter(|&&d| d != 1).count() <= 1, "{name} is not per-channel: {:?}", t.dims());
    Ok(t.reshape((1, n, 1))?)
}

/// Causal width-7 filter on each channel separately.
struct Depthwise {
    taps: Vec<Tensor>,
    dilation: usize,
    key: String,
}

impl Depthwise {
    /// `w` is `[C, 7]`.
    fn new(w: &Tensor, dilation: usize, key: String) -> Result<Self> {
        let (c, k) = w.dims2()?;
        ensure!(k == KERNEL, "{key}: kernel {k}");
        let taps = (0..k).map(|i| w.narrow(1, i, 1)?.contiguous()?.reshape((1, c, 1))).collect::<Result<_, _>>()?;
        Ok(Self { taps, dilation, key })
    }

    fn forward(&self, x: &Tensor, state: Option<&mut StreamState>) -> candle_core::Result<Tensor> {
        let (b, c, len) = x.dims3()?;
        let pad = (KERNEL - 1) * self.dilation;
        let zeros = || Tensor::zeros((b, c, pad), x.dtype(), x.device());
        let x = match state {
            Some(StreamState(s)) => {
                let history = match s.get(&self.key) {
                    Some(h) => h.clone(),
                    None => zeros()?,
                };
                let x = Tensor::cat(&[&history, x], 2)?;
                s.insert(self.key.clone(), x.narrow(2, len, pad)?.contiguous()?);
                x
            }
            None => Tensor::cat(&[&zeros()?, x], 2)?,
        };
        let mut y = x.narrow(2, 0, len)?.broadcast_mul(&self.taps[0])?;
        for (i, tap) in self.taps.iter().enumerate().skip(1) {
            y = (y + x.narrow(2, i * self.dilation, len)?.broadcast_mul(tap)?)?;
        }
        Ok(y)
    }
}

/// Width-1 convolution.
struct Pointwise {
    w: Tensor,
    b: Tensor,
}

impl Pointwise {
    fn load(ws: &Weights, w: &str, b: &str) -> Result<Self> {
        Ok(Self { w: ws.take_any(w)?.squeeze(1)?.unsqueeze(0)?.contiguous()?, b: channels(ws, b)? })
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let (b, _, _) = x.dims3()?;
        let (_, o, i) = self.w.dims3()?;
        self.w.broadcast_as((b, o, i))?.contiguous()?.matmul(x)?.broadcast_add(&self.b)
    }
}

struct Residual {
    a0: Snake,
    conv: Depthwise,
    b1: Tensor,
    a2: Snake,
    mix: Pointwise,
}

struct Block {
    scale: Tensor,
    shift: Tensor,
    act: Snake,
    up: Tensor,
    up_b: Tensor,
    stride: usize,
    key: String,
    residuals: Vec<Residual>,
}

impl Block {
    fn load(ws: &Weights, i: usize, stride: usize) -> Result<Self> {
        let p = format!("b{i}");
        let up = ws.take_any(&format!("{p}.up_w"))?; // [out, kernel, in]
        let (o, k, c) = up.dims3()?;
        // With kernel = 2 * stride, each output sample gets exactly two input frames.
        ensure!(k == 2 * stride, "{p}: kernel {k} with stride {stride}");
        let residuals = [1, 3, 9]
            .into_iter()
            .enumerate()
            .map(|(j, dilation)| {
                let r = format!("{p}.r{j}");
                Ok(Residual {
                    a0: Snake::load(ws, &format!("{r}.a0"))?,
                    conv: Depthwise::new(&ws.take_any(&format!("{r}.w1"))?.squeeze(2)?, dilation, r.clone())?,
                    b1: channels(ws, &format!("{r}.b1"))?,
                    a2: Snake::load(ws, &format!("{r}.a2"))?,
                    mix: Pointwise::load(ws, &format!("{r}.w3"), &format!("{r}.b3"))?,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            scale: channels(ws, &format!("{p}.sr_scale"))?,
            shift: channels(ws, &format!("{p}.sr_bias"))?,
            act: Snake::load(ws, &format!("{p}.up_a"))?,
            up: up.permute((2, 0, 1))?.contiguous()?.reshape((c, o * k))?,
            up_b: channels(ws, &format!("{p}.up_b"))?,
            stride,
            key: p,
            residuals,
        })
    }

    /// Transposed convolution, dropping (or carrying to the next chunk) the overhanging tail.
    fn upsample(&self, x: &Tensor, state: Option<&mut StreamState>) -> candle_core::Result<Tensor> {
        let ((b, c, l), s) = (x.dims3()?, self.stride);
        let o = self.up_b.dim(1)?;
        let y = x.transpose(1, 2)?.contiguous()?.reshape((b * l, c))?.matmul(&self.up)?;
        let y = y.reshape((b, l, o, 2 * s))?;
        let (head, tail) = (y.narrow(3, 0, s)?, y.narrow(3, s, s)?);
        let carried = tail.narrow(1, l - 1, 1)?.contiguous()?;
        let first = match state {
            Some(StreamState(m)) => m.insert(self.key.clone(), carried.clone()),
            None => None,
        };
        let first = match first {
            Some(t) => t,
            None => carried.zeros_like()?,
        };
        let y = (head + Tensor::cat(&[&first, &tail.narrow(1, 0, l - 1)?], 1)?)?;
        y.transpose(1, 2)?.contiguous()?.reshape((b, o, l * s))
    }

    fn forward(&self, x: &Tensor, mut state: Option<&mut StreamState>) -> candle_core::Result<Tensor> {
        let x = self.act.forward(&x.broadcast_mul(&self.scale)?.broadcast_add(&self.shift)?)?;
        let mut x = self.upsample(&x, state.as_deref_mut())?.broadcast_add(&self.up_b)?;
        for r in &self.residuals {
            let y = r.conv.forward(&r.a0.forward(&x)?, state.as_deref_mut())?.broadcast_add(&r.b1)?;
            x = (x + r.mix.forward(&r.a2.forward(&y)?)?)?;
        }
        Ok(x)
    }
}

pub struct Vocoder {
    in0: Depthwise,
    in0_b: Tensor,
    in1: Pointwise,
    blocks: Vec<Block>,
    out_a: Snake,
    out: Depthwise,
    out_b: Tensor,
}

impl Vocoder {
    pub fn load(path: &Path, rates: &[usize], device: &Device) -> Result<Self> {
        let ws = Weights::load(path, device, DType::F32)?;
        let v = Self {
            in0: Depthwise::new(&ws.take_any("in0.w")?.squeeze(2)?, 1, "in".into())?,
            in0_b: channels(&ws, "in0.b")?,
            in1: Pointwise::load(&ws, "in1.w", "in1.b")?,
            blocks: rates.iter().enumerate().map(|(i, &s)| Block::load(&ws, i, s)).collect::<Result<_>>()?,
            out_a: Snake::load(&ws, "out.a")?,
            out: Depthwise::new(&ws.take_any("out.w")?.squeeze(0)?.t()?, 1, "out".into())?,
            out_b: channels(&ws, "out.b")?,
        };
        ws.finish()?;
        Ok(v)
    }

    /// Decode latents `[1, L, F]`. Pass the same `state` for each chunk of a stream.
    pub fn decode(&self, latents: &Tensor, mut state: Option<&mut StreamState>) -> Result<Vec<f32>> {
        let x = latents.to_dtype(DType::F32)?.transpose(1, 2)?.contiguous()?;
        let x = self.in0.forward(&x, state.as_deref_mut())?.broadcast_add(&self.in0_b)?;
        let mut x = self.in1.forward(&x)?;
        for b in &self.blocks {
            x = b.forward(&x, state.as_deref_mut())?;
        }
        // The last layer has one output channel: filter each channel, then add them up.
        let x = self.out.forward(&self.out_a.forward(&x)?, state)?.sum_keepdim(1)?;
        Ok(x.broadcast_add(&self.out_b)?.tanh()?.flatten_all()?.to_vec1()?)
    }
}
