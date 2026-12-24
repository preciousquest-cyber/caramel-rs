//! The full acoustic model and its autoregressive step.

use crate::{
    config::{LocalConfig, ModelConfig},
    flow::FlowEstimator,
    nn::{Linear, RotaryTable},
    transformer::{KvCache, StackShape, TransformerStack},
    weights::Weights,
};
use anyhow::{Context, Result};
use candle_core::{DType, Device, Tensor, D};
use std::{path::Path, sync::Arc};

/// A voice: cached keys and values of a reference recording, plus its mean latent.
pub struct Voice {
    base: Vec<(Tensor, Tensor)>,
    residual: Vec<(Tensor, Tensor)>,
    pub vec: Vec<f32>,
}

impl Voice {
    pub fn load(ws: &Weights, name: &str) -> Result<Self> {
        let pairs = |p: &str| -> Result<Vec<(Tensor, Tensor)>> {
            let k = ws.take_any(&format!("{name}.{p}k"))?;
            let v = ws.take_any(&format!("{name}.{p}v"))?;
            (0..k.dim(0)?).map(|i| Ok((k.get(i)?, v.get(i)?))).collect()
        };
        Ok(Self {
            base: pairs("b")?,
            residual: pairs("r")?,
            vec: ws.take_any(&format!("{name}.vec"))?.to_dtype(DType::F32)?.to_vec1()?,
        })
    }

    /// Length of the reference recording in tokens.
    pub fn prefix_len(&self) -> Result<usize> {
        Ok(self.base.first().context("voice has no layers")?.0.dim(2)?)
    }
}

/// Generation state after the prompt or after some audio patches.
pub struct State {
    pub lm_h: Tensor,
    pub res_h: Tensor,
    base: Vec<KvCache>,
    residual: Vec<KvCache>,
}

impl State {
    pub fn repeat(&self, batch: usize) -> Result<Self> {
        let caches = |c: &[KvCache]| c.iter().map(|c| c.repeat(batch)).collect::<candle_core::Result<Vec<_>>>();
        Ok(Self {
            lm_h: self.lm_h.repeat((batch, 1))?,
            res_h: self.res_h.repeat((batch, 1))?,
            base: caches(&self.base)?,
            residual: caches(&self.residual)?,
        })
    }
}

pub struct AcousticModel {
    embed: Tensor,
    base_lm: TransformerStack,
    residual_lm: TransformerStack,
    enc_token: Tensor,
    enc_in: Linear,
    encoder: TransformerStack,
    pub estimator: FlowEstimator,
    fsq_in: Linear,
    fsq_out: Linear,
    fsq_scale: f64,
    enc_to_lm: Linear,
    lm_to_dit: Linear,
    res_to_dit: Linear,
    fusion: Linear,
    stop_proj: Linear,
    stop_head: Linear,
}

fn last(x: &Tensor) -> candle_core::Result<Tensor> {
    x.narrow(1, x.dim(1)? - 1, 1)?.squeeze(1)?.contiguous()
}

impl AcousticModel {
    pub fn load(cfg: &ModelConfig, path: &Path, device: &Device, dtype: DType) -> Result<Self> {
        let weights = Weights::load(path, device, dtype)?;
        let ws = &weights;
        let b = &cfg.backbone;
        let (h, e, f) = (b.hidden_size, cfg.encoder.hidden_size, cfg.flow.hidden_size);
        let lm = |layers| StackShape {
            hidden: h,
            intermediate: b.intermediate_size,
            layers,
            heads: b.num_heads,
            kv_heads: b.num_kv_heads,
            head_dim: b.head_dim,
            eps: b.rms_eps,
        };
        let local = |c: &LocalConfig| StackShape {
            hidden: c.hidden_size,
            intermediate: c.intermediate_size,
            layers: c.num_layers,
            heads: c.num_heads,
            kv_heads: b.num_kv_heads,
            head_dim: c.head_dim,
            eps: b.rms_eps,
        };
        let lm_rope = Arc::new(RotaryTable::new(b, b.head_dim, cfg.max_length, device)?);
        let local_rope = Arc::new(RotaryTable::new(b, cfg.flow.head_dim, 64, device)?);
        let res_rope = (!b.residual_no_rope).then(|| lm_rope.clone());
        let model = Self {
            embed: ws.take("base_lm.embed_tokens.weight", &[b.vocab_size, h])?,
            base_lm: TransformerStack::load(ws, "base_lm", lm(b.num_layers), Some(lm_rope))?,
            residual_lm: TransformerStack::load(ws, "residual_lm", lm(b.residual_layers), res_rope)?,
            enc_token: ws.take("feat_encoder.special_token", &[1, 1, 1, e])?.reshape((1, 1, e))?,
            enc_in: Linear::load(ws, "feat_encoder.in_proj", cfg.feat_dim, e, true)?,
            encoder: TransformerStack::load(ws, "feat_encoder.encoder", local(&cfg.encoder), Some(local_rope.clone()))?,
            estimator: FlowEstimator::load(ws, "feat_decoder.estimator", local(&cfg.flow), cfg.feat_dim, local_rope)?,
            fsq_in: Linear::load(ws, "fsq_layer.in_proj", h, cfg.fsq_dim, true)?,
            fsq_out: Linear::load(ws, "fsq_layer.out_proj", cfg.fsq_dim, h, true)?,
            fsq_scale: cfg.fsq_scale as f64,
            enc_to_lm: Linear::load(ws, "enc_to_lm_proj", e, h, true)?,
            lm_to_dit: Linear::load(ws, "lm_to_dit_proj", h, f, true)?,
            res_to_dit: Linear::load(ws, "res_to_dit_proj", h, f, true)?,
            fusion: Linear::load(ws, "fusion_concat_proj", 2 * h, h, true)?,
            stop_proj: Linear::load(ws, "stop_proj", h, h, true)?,
            stop_head: Linear::load(ws, "stop_head", h, 2, false)?,
        };
        weights.finish()?;
        Ok(model)
    }

    /// Run the text prompt after a voice's reference recording, leaving room for `extra` patches.
    pub fn prefill(&self, ids: &[u32], voice: &Voice, extra: usize) -> Result<State> {
        let capacity = voice.prefix_len()? + ids.len() + extra;
        let caches = |kv: &[(Tensor, Tensor)]| {
            kv.iter().map(|(k, v)| KvCache::from_prefix(k, v, 1, capacity)).collect::<candle_core::Result<Vec<_>>>()
        };
        let (mut base, mut residual) = (caches(&voice.base)?, caches(&voice.residual)?);
        let emb = self.embed.index_select(&Tensor::new(ids, self.embed.device())?, 0)?.unsqueeze(0)?;
        let out = self.base_lm.forward_cached(&emb, &mut base)?;
        let fused = self.fusion.forward(&Tensor::cat(&[&out, &out.zeros_like()?], 2)?)?;
        let res = self.residual_lm.forward_cached(&fused, &mut residual)?;
        Ok(State { lm_h: last(&out)?, res_h: last(&res)?, base, residual })
    }

    /// Conditioning for the flow estimator, `[B, 2, H]`.
    pub fn flow_condition(&self, s: &State) -> Result<Tensor> {
        Ok(Tensor::stack(&[self.lm_to_dit.forward(&s.lm_h)?, self.res_to_dit.forward(&s.res_h)?], 1)?)
    }

    /// Whether each sequence ends with the patch generated from this state.
    pub fn should_stop(&self, s: &State) -> Result<Vec<bool>> {
        let logits = self.stop_head.forward(&self.stop_proj.forward(&s.lm_h)?.silu()?)?;
        let ids: Vec<u32> = logits.to_dtype(DType::F32)?.argmax(D::Minus1)?.to_vec1()?;
        Ok(ids.into_iter().map(|i| i == 1).collect())
    }

    /// Feed one generated patch `[B, P, F]` back into both language models.
    pub fn advance(&self, s: &mut State, patch: &Tensor) -> Result<()> {
        let (b, _, _) = patch.dims3()?;
        let h = self.enc_in.forward(patch)?;
        let cls = self.enc_token.broadcast_as((b, 1, h.dim(2)?))?;
        let enc = self.encoder.forward(&Tensor::cat(&[&cls, &h], 1)?)?.narrow(1, 0, 1)?.contiguous()?;
        let emb = self.enc_to_lm.forward(&enc)?;
        let lm = self.base_lm.forward_cached(&emb, &mut s.base)?;
        let q = self.fsq_in.forward(&lm)?.tanh()?;
        let q = self.fsq_out.forward(&((q * self.fsq_scale)?.round()? / self.fsq_scale)?)?;
        let fused = self.fusion.forward(&Tensor::cat(&[&q, &emb], 2)?)?;
        let res = self.residual_lm.forward_cached(&fused, &mut s.residual)?;
        s.lm_h = q.squeeze(1)?;
        s.res_h = res.squeeze(1)?;
        Ok(())
    }
}
