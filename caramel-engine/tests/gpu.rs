//! Check the GPU against the CPU one part at a time, so it fits in about 1 GB of free GPU memory.
//!
//! `cargo test --release -p caramel-engine --features cuda --test gpu -- --ignored --nocapture --test-threads=1`
#![cfg(any(feature = "cuda", feature = "metal"))]

use anyhow::Result;
use candle_core::{DType, Device, Tensor};
use caramel_core::{
    flow::FlowEstimator,
    nn::RotaryTable,
    transformer::{KvCache, StackShape, TransformerStack},
    ModelConfig, Weights,
};
use caramel_vocoder::{StreamState, Vocoder};
use std::{path::PathBuf, sync::Arc};

fn weights(f: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../weights").join(f)
}

fn gpu() -> Result<Device> {
    Ok(if cfg!(feature = "cuda") { Device::new_cuda(0)? } else { Device::new_metal(0)? })
}

fn noise(shape: (usize, usize, usize), seed: u32) -> Result<Tensor> {
    let mut s = seed;
    let v: Vec<f32> = (0..shape.0 * shape.1 * shape.2)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 8) as f32 / 8388608.0 - 1.0
        })
        .collect();
    Ok(Tensor::from_vec(v, shape, &Device::Cpu)?)
}

#[track_caller]
fn close(name: &str, got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len());
    let err = got.iter().zip(want).map(|(a, b)| (a - b).powi(2)).sum::<f32>().sqrt()
        / want.iter().map(|x| x * x).sum::<f32>().sqrt();
    println!("{name}: relative error {err:.2e}");
    assert!(err < tol, "{name}: {err:.2e} is over {tol:.0e}");
}

fn flat(t: &Tensor) -> Result<Vec<f32>> {
    Ok(t.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?)
}

#[test]
#[ignore]
fn flow_estimator() -> Result<()> {
    let cfg = ModelConfig::load(&weights("config.json"))?;
    let (b, f) = (&cfg.backbone, &cfg.flow);
    let shape = StackShape {
        hidden: f.hidden_size,
        intermediate: f.intermediate_size,
        layers: f.num_layers,
        heads: f.num_heads,
        kv_heads: b.num_kv_heads,
        head_dim: f.head_dim,
        eps: b.rms_eps,
    };
    let run = |device: &Device, dtype: DType| -> Result<Vec<f32>> {
        let ws = Weights::load(&weights("model.safetensors"), device, dtype)?;
        let rope = Arc::new(RotaryTable::new(b, f.head_dim, 64, device)?);
        let est = FlowEstimator::load(&ws, "feat_decoder.estimator", shape, cfg.feat_dim, rope)?;
        let put = |t: Tensor| -> Result<Tensor> { Ok(t.to_dtype(dtype)?.to_device(device)?) };
        let out = est.sample(
            &est.plan(6, "cosine125_180")?,
            &put(noise((2, 4, 64), 1)?)?,
            &put(noise((2, 2, f.hidden_size), 2)?)?,
            &put(noise((2, 4, 64), 3)?)?,
        )?;
        flat(&out)
    };
    let cpu = run(&Device::Cpu, DType::F32)?;
    close("flow bf16", &run(&gpu()?, DType::BF16)?, &cpu, 0.05);
    Ok(())
}

/// The residual LM: prefill, then single cached steps.
#[test]
#[ignore]
fn cached_transformer() -> Result<()> {
    let cfg = ModelConfig::load(&weights("config.json"))?;
    let b = &cfg.backbone;
    let shape = StackShape {
        hidden: b.hidden_size,
        intermediate: b.intermediate_size,
        layers: b.residual_layers,
        heads: b.num_heads,
        kv_heads: b.num_kv_heads,
        head_dim: b.head_dim,
        eps: b.rms_eps,
    };
    let run = |device: &Device, dtype: DType| -> Result<Vec<f32>> {
        let ws = Weights::load(&weights("model.safetensors"), device, dtype)?;
        let voices = Weights::load(&weights("voices.safetensors"), device, dtype)?;
        let rope = Arc::new(RotaryTable::new(b, b.head_dim, 256, device)?);
        let lm = TransformerStack::load(&ws, "residual_lm", shape, Some(rope))?;
        let (k, v) = (voices.take_any("caramel-2-male.rk")?, voices.take_any("caramel-2-male.rv")?);
        let mut caches =
            (0..shape.layers).map(|i| Ok(KvCache::from_prefix(&k.get(i)?, &v.get(i)?, 2, 64)?)).collect::<Result<Vec<_>>>()?;
        let mut out = Vec::new();
        for (i, len) in [9, 1, 1, 1].into_iter().enumerate() {
            let x = noise((2, len, b.hidden_size), i as u32)?.to_dtype(dtype)?.to_device(device)?;
            out.extend(flat(&lm.forward_cached(&x, &mut caches)?)?);
        }
        Ok(out)
    };
    let cpu = run(&Device::Cpu, DType::F32)?;
    close("cached bf16", &run(&gpu()?, DType::BF16)?, &cpu, 0.05);
    Ok(())
}

#[test]
#[ignore]
fn vocoder() -> Result<()> {
    let cfg = ModelConfig::load(&weights("config.json"))?;
    let lat = noise((1, 24, 64), 7)?;
    let load = |d: &Device| Vocoder::load(&weights("vocoder.safetensors"), &cfg.vocoder_rates, d);
    let cpu = load(&Device::Cpu)?.decode(&lat, None)?;
    let d = gpu()?;
    let v = load(&d)?;
    let lat = lat.to_device(&d)?;
    close("vocoder", &v.decode(&lat, None)?, &cpu, 1e-3);
    let mut state = StreamState::default();
    let mut got = Vec::new();
    for i in 0..3 {
        got.extend(v.decode(&lat.narrow(1, i * 8, 8)?, Some(&mut state))?);
    }
    close("streamed vocoder", &got, &cpu, 1e-3);
    Ok(())
}
