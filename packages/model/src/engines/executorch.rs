//! ExecuTorch engine: `.pte` programs exported with `python/export_executorch.py` and run
//! through the `executorch` crate (C++ ExecuTorch 1.4.1 built from source, see `build.rs`).
//!
//! Delegates: XNNPACK (CPU), Core ML, MPS, or none (optimized/portable CPU kernels).
//! ExecuTorch returns outputs in the method's planned memory, valid only until the next
//! call, so the KV cache and cross K/V are copied into host buffers (the cache buffers are
//! reused, no per-step allocation). Inputs are passed as zero-copy views.

use std::path::{Path, PathBuf};

use anyhow::{Context, anyhow};
use executorch::{
    evalue::EValue,
    module::{LoadMode, Module, ModuleBuilder},
    tensor::{Scalar, TensorPtr, View},
};
use ndarray::{ArrayView, IxDyn};

use crate::{
    engine::{Engine, EngineInfo, argmax, cache_shape, cross_shape, mel_shape},
    fixtures::Dims,
};

fn et(error: executorch::Error) -> anyhow::Error {
    anyhow!("ExecuTorch: {error:?}")
}

fn load(path: &Path) -> anyhow::Result<Module<'static>> {
    let mut module = ModuleBuilder::new(path).load_mode(LoadMode::Mmap).build();
    module
        .load_method("forward", None, None)
        .map_err(et)
        .with_context(|| format!("loading {}", path.display()))?;
    Ok(module)
}

fn tensor<'a, S: Scalar>(data: &'a [S], shape: &[usize]) -> anyhow::Result<TensorPtr<'a, View<S>>> {
    let view = ArrayView::from_shape(IxDyn(shape), data)?;
    TensorPtr::from_array_view(view).map_err(et)
}

/// Copies an output tensor into `dst` (resized to fit).
fn copy_out(value: &EValue<'_>, dst: &mut Vec<f32>) -> anyhow::Result<()> {
    let tensor = value.as_tensor();
    let view = tensor.as_typed::<f32>();
    let array = view.as_array_dyn();
    dst.clear();
    match array.as_slice() {
        Some(slice) => dst.extend_from_slice(slice),
        None => dst.extend(array.iter().copied()),
    }
    Ok(())
}

pub struct EtEngine {
    encoder: Module<'static>,
    decoder: Module<'static>,
    backend: String,
    dims: Dims,
    dir: PathBuf,
}

impl EtEngine {
    /// `dir` holds `encoder.pte` and `decoder_step.pte`; its name is the delegate.
    pub fn new(dir: &Path, dims: Dims) -> anyhow::Result<Self> {
        Ok(Self {
            encoder: load(&dir.join("encoder.pte"))?,
            decoder: load(&dir.join("decoder_step.pte"))?,
            backend: dir
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned(),
            dims,
            dir: dir.to_owned(),
        })
    }
}

impl Engine for EtEngine {
    type Cross = (Vec<f32>, Vec<f32>);
    type Cache = (Vec<f32>, Vec<f32>);
    type Logits = Vec<f32>;
    type Token = u32;

    fn info(&self) -> EngineInfo {
        EngineInfo {
            framework: "executorch".into(),
            config: format!("executorch-{}", self.backend),
            device: match self.backend.as_str() {
                "mps" => "gpu",
                "coreml" => "ane",
                _ => "cpu",
            }
            .into(),
            backend: format!("ExecuTorch 1.4.1 ({} delegate)", self.backend),
            dtype: "f32".into(),
            artifact: self.dir.display().to_string(),
        }
    }

    fn encode(&mut self, mel: &[f32]) -> anyhow::Result<Self::Cross> {
        let mel = tensor(mel, &mel_shape(&self.dims))?;
        let out = self.encoder.forward(&[EValue::new(&mel)]).map_err(et)?;
        let len = cross_shape(&self.dims).iter().product();
        let (mut k, mut v) = (Vec::with_capacity(len), Vec::with_capacity(len));
        copy_out(&out[0], &mut k)?;
        copy_out(&out[1], &mut v)?;
        Ok((k, v))
    }

    fn empty_cache(&mut self) -> anyhow::Result<Self::Cache> {
        let len = cache_shape(&self.dims).iter().product();
        Ok((vec![0.0; len], vec![0.0; len]))
    }

    fn token(&mut self, id: u32) -> anyhow::Result<Self::Token> {
        Ok(id)
    }

    fn step(
        &mut self,
        token: &Self::Token,
        offset: usize,
        mut cache: Self::Cache,
        cross: &Self::Cross,
    ) -> anyhow::Result<(Self::Logits, Self::Cache)> {
        let tokens = [i32::try_from(*token)?];
        let offset = [i32::try_from(offset)?];
        let cache_dims = cache_shape(&self.dims);
        let cross_dims = cross_shape(&self.dims);
        let mut logits = Vec::with_capacity(self.dims.n_vocab);
        {
            let inputs = [tensor(&tokens, &[1, 1])?, tensor(&offset, &[1])?];
            let floats = [
                tensor(&cache.0, &cache_dims)?,
                tensor(&cache.1, &cache_dims)?,
                tensor(&cross.0, &cross_dims)?,
                tensor(&cross.1, &cross_dims)?,
            ];
            let args = [
                EValue::new(&inputs[0]),
                EValue::new(&inputs[1]),
                EValue::new(&floats[0]),
                EValue::new(&floats[1]),
                EValue::new(&floats[2]),
                EValue::new(&floats[3]),
            ];
            let out = self.decoder.forward(&args).map_err(et)?;
            copy_out(&out[0], &mut logits)?;
            // The input views are no longer read once `forward` returned: overwrite the cache
            // buffers in place with the new cache.
            drop(args);
            drop(floats);
            copy_out(&out[1], &mut cache.0)?;
            copy_out(&out[2], &mut cache.1)?;
        }
        Ok((logits, cache))
    }

    fn argmax(&mut self, logits: &Self::Logits) -> anyhow::Result<Self::Token> {
        Ok(u32::try_from(argmax(logits))?)
    }

    fn read_token(&mut self, token: &Self::Token) -> anyhow::Result<u32> {
        Ok(*token)
    }

    fn sync(&mut self) -> anyhow::Result<()> {
        Ok(())
    }

    fn cross_to_host(&mut self, cross: &Self::Cross) -> anyhow::Result<(Vec<f32>, Vec<f32>)> {
        Ok(cross.clone())
    }
}
