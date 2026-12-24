//! The transformer stack used by all four sub-models.

use crate::{
    nn::{apply_rope, softmax, Linear, RmsNorm, RotaryTable},
    weights::Weights,
};
use candle_core::{DType, Device, Result, Tensor};
use std::sync::Arc;

#[derive(Debug, Clone, Copy)]
pub struct StackShape {
    pub hidden: usize,
    pub intermediate: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub eps: f64,
}

/// Preallocated keys and values for one layer, `[B, kv_heads, capacity, D]`.
pub struct KvCache {
    k: Tensor,
    v: Tensor,
    len: usize,
}

impl KvCache {
    /// Start a cache from existing keys and values, repeated over the batch.
    pub fn from_prefix(k: &Tensor, v: &Tensor, batch: usize, capacity: usize) -> Result<Self> {
        let (_, heads, len, dim) = k.dims4()?;
        let grow = |t: &Tensor| -> Result<Tensor> {
            let full = Tensor::zeros((batch, heads, capacity, dim), t.dtype(), t.device())?;
            full.slice_set(&t.repeat((batch, 1, 1, 1))?.contiguous()?, 2, 0)?;
            Ok(full)
        };
        Ok(Self { k: grow(k)?, v: grow(v)?, len })
    }

    /// Copy a batch-of-one cache out to a larger batch.
    pub fn repeat(&self, batch: usize) -> Result<Self> {
        Ok(Self { k: self.k.repeat((batch, 1, 1, 1))?, v: self.v.repeat((batch, 1, 1, 1))?, len: self.len })
    }

    fn append(&mut self, k: &Tensor, v: &Tensor) -> Result<(Tensor, Tensor)> {
        self.k.slice_set(&k.contiguous()?, 2, self.len)?;
        self.v.slice_set(&v.contiguous()?, 2, self.len)?;
        self.len += k.dim(2)?;
        Ok((self.k.narrow(2, 0, self.len)?, self.v.narrow(2, 0, self.len)?))
    }
}

struct Block {
    shape: StackShape,
    qkv: Linear,
    out: Linear,
    gate_up: Linear,
    down: Linear,
    norm1: RmsNorm,
    norm2: RmsNorm,
}

impl Block {
    fn load(ws: &Weights, p: &str, s: StackShape) -> anyhow::Result<Self> {
        let (q, kv) = (s.heads * s.head_dim, s.kv_heads * s.head_dim);
        let names = |part: &str, ks: &[&str]| -> Vec<String> {
            ks.iter().map(|k| format!("{p}.{part}.{k}_proj.weight")).collect()
        };
        Ok(Self {
            shape: s,
            qkv: Linear::new(ws.take_cat(&names("self_attn", &["q", "k", "v"]), &[q + 2 * kv, s.hidden])?, None)?,
            out: Linear::load(ws, &format!("{p}.self_attn.o_proj"), q, s.hidden, false)?,
            gate_up: Linear::new(ws.take_cat(&names("mlp", &["gate", "up"]), &[2 * s.intermediate, s.hidden])?, None)?,
            down: Linear::load(ws, &format!("{p}.mlp.down_proj"), s.intermediate, s.hidden, false)?,
            norm1: RmsNorm::load(ws, &format!("{p}.input_layernorm"), s.hidden, s.eps)?,
            norm2: RmsNorm::load(ws, &format!("{p}.post_attention_layernorm"), s.hidden, s.eps)?,
        })
    }

    fn attention(
        &self,
        x: &Tensor,
        rope: Option<&(Tensor, Tensor)>,
        mask: Option<&Tensor>,
        cache: Option<&mut KvCache>,
    ) -> Result<Tensor> {
        let s = &self.shape;
        let (b, l, _) = x.dims3()?;
        let (qd, kd) = (s.heads * s.head_dim, s.kv_heads * s.head_dim);
        let qkv = self.qkv.forward(x)?;
        let split = |at: usize, dim: usize, heads: usize| {
            qkv.narrow(2, at, dim)?.reshape((b, l, heads, s.head_dim))?.transpose(1, 2)
        };
        let (mut q, mut k, mut v) =
            (split(0, qd, s.heads)?, split(qd, kd, s.kv_heads)?, split(qd + kd, kd, s.kv_heads)?);
        if let Some(rope) = rope {
            q = apply_rope(&q, rope)?;
            k = apply_rope(&k, rope)?;
        }
        if let Some(cache) = cache {
            (k, v) = cache.append(&k, &v)?;
        }
        // Consecutive query heads share a key/value head. Folding each group into the
        // length dimension avoids copying the keys and values once per query head.
        let group = s.heads / s.kv_heads;
        let q = q.contiguous()?.reshape((b, s.kv_heads, group * l, s.head_dim))?;
        let scores = q.matmul(&k.transpose(2, 3)?.contiguous()?)?;
        let mut scores = (scores.to_dtype(DType::F32)? * (s.head_dim as f64).powf(-0.5))?;
        if let Some(mask) = mask {
            let total = k.dim(2)?;
            scores = scores
                .reshape((b, s.kv_heads, group, l, total))?
                .broadcast_add(mask)?
                .reshape((b, s.kv_heads, group * l, total))?;
        }
        let y = softmax(&scores)?.to_dtype(v.dtype())?.matmul(&v.contiguous()?)?;
        self.out.forward(&y.reshape((b, s.heads, l, s.head_dim))?.transpose(1, 2)?.reshape((b, l, qd))?)
    }

    fn forward(
        &self,
        x: &Tensor,
        rope: Option<&(Tensor, Tensor)>,
        mask: Option<&Tensor>,
        cache: Option<&mut KvCache>,
    ) -> Result<Tensor> {
        let x = (x + self.attention(&self.norm1.forward(x)?, rope, mask, cache)?)?;
        let h = self.gate_up.forward(&self.norm2.forward(&x)?)?;
        let n = self.shape.intermediate;
        &x + self.down.forward(&(h.narrow(2, 0, n)?.silu()? * h.narrow(2, n, n)?)?)?
    }
}

/// `[L, past + L]`: zero where attention is allowed, a large negative value elsewhere.
fn causal_mask(l: usize, past: usize, device: &Device) -> Result<Tensor> {
    let total = past + l;
    let m: Vec<f32> = (0..l).flat_map(|i| (0..total).map(move |j| if j <= past + i { 0.0 } else { -1e9 })).collect();
    Tensor::from_vec(m, (l, total), device)
}

pub struct TransformerStack {
    blocks: Vec<Block>,
    norm: RmsNorm,
    rope: Option<Arc<RotaryTable>>,
}

impl TransformerStack {
    pub fn load(ws: &Weights, p: &str, s: StackShape, rope: Option<Arc<RotaryTable>>) -> anyhow::Result<Self> {
        let blocks =
            (0..s.layers).map(|i| Block::load(ws, &format!("{p}.layers.{i}"), s)).collect::<anyhow::Result<_>>()?;
        Ok(Self { blocks, norm: RmsNorm::load(ws, &format!("{p}.norm"), s.hidden, s.eps)?, rope })
    }

    /// Every position sees every other.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let rope = self.rope.as_ref().map(|r| r.slice(0, x.dim(1)?)).transpose()?;
        let mut x = x.clone();
        for b in &self.blocks {
            x = b.forward(&x, rope.as_ref(), None, None)?;
        }
        self.norm.forward(&x)
    }

    /// Causal pass that continues from, and extends, `caches`.
    pub fn forward_cached(&self, x: &Tensor, caches: &mut [KvCache]) -> Result<Tensor> {
        if caches.len() != self.blocks.len() {
            candle_core::bail!("{} caches for {} layers", caches.len(), self.blocks.len());
        }
        let (l, past) = (x.dim(1)?, caches[0].len);
        let rope = self.rope.as_ref().map(|r| r.slice(past, l)).transpose()?;
        let mask = if l > 1 { Some(causal_mask(l, past, x.device())?) } else { None };
        let mut x = x.clone();
        for (b, c) in self.blocks.iter().zip(caches) {
            x = b.forward(&x, rope.as_ref(), mask.as_ref(), Some(c))?;
        }
        self.norm.forward(&x)
    }
}
