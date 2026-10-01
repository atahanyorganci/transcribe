//! tract engine: pure-Rust ONNX inference on the CPU.

use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use anyhow::Context;
use tract_onnx::prelude::*;

use crate::{
    engine::{Engine, EngineInfo, argmax, cache_shape, mel_shape},
    fixtures::Dims,
};

type Plan = Arc<TypedRunnableModel>;

pub struct TractEngine {
    encoder: Plan,
    decoder: Plan,
    dims: Dims,
    dir: PathBuf,
}

fn plan(path: &Path) -> anyhow::Result<Plan> {
    tract_onnx::onnx()
        .model_for_path(path)
        .and_then(|model| model.into_optimized())
        .and_then(|model| model.into_runnable())
        .with_context(|| format!("loading {} with tract", path.display()))
}

fn f32s(value: &TValue) -> anyhow::Result<&[f32]> {
    value.try_as_plain_ram()?.as_slice::<f32>()
}

impl TractEngine {
    pub fn new(dir: &Path, dims: Dims) -> anyhow::Result<Self> {
        Ok(Self {
            encoder: plan(&dir.join("encoder.onnx"))?,
            decoder: plan(&dir.join("decoder_step.onnx"))?,
            dims,
            dir: dir.to_owned(),
        })
    }
}

impl Engine for TractEngine {
    type Cross = (TValue, TValue);
    type Cache = (TValue, TValue);
    type Logits = TValue;
    type Token = u32;

    fn info(&self) -> EngineInfo {
        let export = self.dir.file_name().unwrap_or_default().to_string_lossy();
        EngineInfo {
            framework: "tract".into(),
            config: format!("tract-cpu-{export}"),
            device: "cpu".into(),
            backend: "tract 0.23".into(),
            dtype: "f32".into(),
            artifact: self.dir.display().to_string(),
        }
    }

    fn encode(&mut self, mel: &[f32]) -> anyhow::Result<Self::Cross> {
        let mel = Tensor::from_shape(&mel_shape(&self.dims), mel)?;
        let mut out = self.encoder.run(tvec![mel.into_tvalue()])?;
        let v = out.pop().context("cross_v")?;
        let k = out.pop().context("cross_k")?;
        Ok((k, v))
    }

    fn empty_cache(&mut self) -> anyhow::Result<Self::Cache> {
        let zeros = Tensor::zero::<f32>(&cache_shape(&self.dims))?.into_tvalue();
        Ok((zeros.clone(), zeros))
    }

    fn token(&mut self, id: u32) -> anyhow::Result<Self::Token> {
        Ok(id)
    }

    fn step(
        &mut self,
        token: &Self::Token,
        offset: usize,
        cache: Self::Cache,
        cross: &Self::Cross,
    ) -> anyhow::Result<(Self::Logits, Self::Cache)> {
        let tokens = Tensor::from_shape(&[1, 1], &[i32::try_from(*token)?])?;
        let offset = Tensor::from_shape(&[1], &[i32::try_from(offset)?])?;
        let mut out = self.decoder.run(tvec![
            tokens.into_tvalue(),
            offset.into_tvalue(),
            cache.0,
            cache.1,
            cross.0.clone(),
            cross.1.clone(),
        ])?;
        let v = out.pop().context("new_self_v")?;
        let k = out.pop().context("new_self_k")?;
        let logits = out.pop().context("logits")?;
        Ok((logits, (k, v)))
    }

    fn argmax(&mut self, logits: &Self::Logits) -> anyhow::Result<Self::Token> {
        Ok(u32::try_from(argmax(f32s(logits)?))?)
    }

    fn read_token(&mut self, token: &Self::Token) -> anyhow::Result<u32> {
        Ok(*token)
    }

    fn sync(&mut self) -> anyhow::Result<()> {
        Ok(())
    }

    fn cross_to_host(&mut self, cross: &Self::Cross) -> anyhow::Result<(Vec<f32>, Vec<f32>)> {
        Ok((f32s(&cross.0)?.to_vec(), f32s(&cross.1)?.to_vec()))
    }
}
