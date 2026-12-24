//! `config.json`.

use anyhow::{Context, Result};
use serde::Deserialize;
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
pub struct ModelConfig {
    pub sample_rate: usize,
    pub patch_size: usize,
    pub feat_dim: usize,
    pub max_length: usize,
    pub fsq_dim: usize,
    pub fsq_scale: usize,
    pub backbone: BackboneConfig,
    pub encoder: LocalConfig,
    pub flow: LocalConfig,
    pub vocoder_rates: Vec<usize>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct BackboneConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rms_eps: f64,
    pub rope_theta: f32,
    pub max_pos: usize,
    pub rope_orig_max_pos: usize,
    pub rope_short_factor: Vec<f32>,
    pub rope_long_factor: Vec<f32>,
    pub residual_layers: usize,
    pub residual_no_rope: bool,
}

/// The patch encoder and the flow estimator share this shape.
#[derive(Debug, Clone, Deserialize)]
pub struct LocalConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub head_dim: usize,
}

impl ModelConfig {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))
    }
}
