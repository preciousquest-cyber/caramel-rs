//! Strict safetensors loading: every tensor must exist, have the expected shape, and be used.

use anyhow::{anyhow, bail, Context, Result};
use candle_core::{DType, Device, Tensor};
use std::{cell::RefCell, collections::HashMap, path::Path};

pub struct Weights {
    map: RefCell<HashMap<String, Tensor>>,
    device: Device,
    dtype: DType,
}

impl Weights {
    pub fn load(path: &Path, device: &Device, dtype: DType) -> Result<Self> {
        let map = candle_core::safetensors::load(path, &Device::Cpu)
            .with_context(|| format!("loading {}", path.display()))?;
        Ok(Self { map: RefCell::new(map), device: device.clone(), dtype })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Take a tensor in its stored type, still on the CPU.
    fn take_raw(&self, name: &str) -> Result<Tensor> {
        self.map.borrow_mut().remove(name).ok_or_else(|| anyhow!("missing weight {name}"))
    }

    fn place(&self, t: Tensor) -> Result<Tensor> {
        Ok(t.to_dtype(self.dtype)?.to_device(&self.device)?)
    }

    pub fn take_any(&self, name: &str) -> Result<Tensor> {
        self.place(self.take_raw(name)?)
    }

    pub fn take(&self, name: &str, shape: &[usize]) -> Result<Tensor> {
        self.take_cat(&[name.to_string()], shape)
    }

    /// Take several matrices and stack them along the output dimension.
    pub fn take_cat(&self, names: &[String], shape: &[usize]) -> Result<Tensor> {
        let parts = names.iter().map(|n| self.take_raw(n)).collect::<Result<Vec<_>>>()?;
        let t = if parts.len() == 1 { parts[0].clone() } else { Tensor::cat(&parts, 0)? };
        if t.dims() != shape {
            bail!("weight {} has shape {:?}, expected {shape:?}", names.join("+"), t.dims());
        }
        self.place(t)
    }

    /// Fail if the file held anything the model didn't ask for.
    pub fn finish(self) -> Result<()> {
        let map = self.map.into_inner();
        if let Some(name) = map.keys().min() {
            bail!("{} unused weights, e.g. {name}", map.len());
        }
        Ok(())
    }
}
