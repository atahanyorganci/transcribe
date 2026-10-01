//! ONNX Runtime engine (`ort` crate, ONNX Runtime 1.28 prebuilt by pyke).
//!
//! Runs the same `.onnx` files Burn imports. Execution providers: CPU, CoreML (MLProgram,
//! selectable compute units) and WebGPU (Dawn on Metal). Inputs and outputs use ONNX
//! Runtime's host memory; outputs (KV cache, cross K/V) are fed back as owned values.

use std::path::{Path, PathBuf};

use anyhow::{Context, anyhow};
use ort::{
    ep::{self, coreml::ComputeUnits},
    session::{Session, builder::GraphOptimizationLevel},
    value::{DynValue, Tensor, TensorRef},
};

use crate::{
    engine::{Engine, EngineInfo, argmax, cache_shape, mel_shape},
    fixtures::Dims,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Provider {
    Cpu,
    /// CoreML with the given compute units.
    CoreMl(ComputeUnits),
    WebGpu,
}

impl Provider {
    pub fn parse(name: &str) -> anyhow::Result<Self> {
        Ok(match name {
            "cpu" => Self::Cpu,
            "coreml" | "coreml-all" => Self::CoreMl(ComputeUnits::All),
            "coreml-gpu" => Self::CoreMl(ComputeUnits::CPUAndGPU),
            "coreml-ane" => Self::CoreMl(ComputeUnits::CPUAndNeuralEngine),
            "coreml-cpu" => Self::CoreMl(ComputeUnits::CPUOnly),
            "webgpu" => Self::WebGpu,
            other => anyhow::bail!("unknown ONNX Runtime provider `{other}`"),
        })
    }

    fn label(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::CoreMl(ComputeUnits::All) => "coreml-all",
            Self::CoreMl(ComputeUnits::CPUAndGPU) => "coreml-gpu",
            Self::CoreMl(ComputeUnits::CPUAndNeuralEngine) => "coreml-ane",
            Self::CoreMl(ComputeUnits::CPUOnly) => "coreml-cpu",
            Self::WebGpu => "webgpu",
        }
    }

    fn device(self) -> &'static str {
        match self {
            Self::Cpu | Self::CoreMl(ComputeUnits::CPUOnly) => "cpu",
            Self::CoreMl(ComputeUnits::CPUAndGPU) | Self::WebGpu => "gpu",
            Self::CoreMl(_) => "ane",
        }
    }
}

pub struct OrtEngine {
    encoder: Session,
    decoder: Session,
    dims: Dims,
    provider: Provider,
    dir: PathBuf,
}

fn session(path: &Path, provider: Provider, cache: &Path) -> anyhow::Result<Session> {
    let eps = match provider {
        Provider::Cpu => vec![ep::CPU::default().build()],
        Provider::CoreMl(units) => {
            std::fs::create_dir_all(cache)?;
            vec![
                ep::CoreML::default()
                    .with_model_format(ep::coreml::ModelFormat::MLProgram)
                    .with_compute_units(units)
                    .with_static_input_shapes(true)
                    .with_model_cache_dir(cache.display())
                    .build()
                    .error_on_failure(),
            ]
        }
        Provider::WebGpu => vec![ep::WebGPU::default().build().error_on_failure()],
    };
    Session::builder()
        .map_err(|e| anyhow!("{e}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| anyhow!("{e}"))?
        .with_execution_providers(eps)
        .map_err(|e| anyhow!("{e}"))?
        .commit_from_file(path)
        .with_context(|| format!("loading {}", path.display()))
}

impl OrtEngine {
    /// `dir` holds `encoder.onnx` and `decoder_step.onnx`; `cache` stores CoreML compiled models.
    pub fn new(dir: &Path, provider: Provider, dims: Dims, cache: &Path) -> anyhow::Result<Self> {
        Ok(Self {
            encoder: session(&dir.join("encoder.onnx"), provider, &cache.join("encoder"))?,
            decoder: session(
                &dir.join("decoder_step.onnx"),
                provider,
                &cache.join("decoder_step"),
            )?,
            dims,
            provider,
            dir: dir.to_owned(),
        })
    }
}

fn take(outputs: &mut ort::session::SessionOutputs<'_>, name: &str) -> anyhow::Result<DynValue> {
    outputs
        .remove(name)
        .ok_or_else(|| anyhow!("missing output `{name}`"))
}

impl Engine for OrtEngine {
    type Cross = (DynValue, DynValue);
    type Cache = (DynValue, DynValue);
    type Logits = DynValue;
    type Token = u32;

    fn info(&self) -> EngineInfo {
        let export = self.dir.file_name().unwrap_or_default().to_string_lossy();
        EngineInfo {
            framework: "ort".into(),
            config: format!("ort-{}-{export}", self.provider.label()),
            device: self.provider.device().into(),
            backend: format!("onnxruntime 1.28 ({})", self.provider.label()),
            dtype: "f32".into(),
            artifact: self.dir.display().to_string(),
        }
    }

    fn encode(&mut self, mel: &[f32]) -> anyhow::Result<Self::Cross> {
        let mel = TensorRef::from_array_view((mel_shape(&self.dims), mel))?;
        let mut out = self.encoder.run(ort::inputs!["mel" => mel])?;
        Ok((take(&mut out, "cross_k")?, take(&mut out, "cross_v")?))
    }

    fn empty_cache(&mut self) -> anyhow::Result<Self::Cache> {
        let shape = cache_shape(&self.dims);
        let zeros = || -> anyhow::Result<DynValue> {
            Ok(Tensor::from_array((shape, vec![0f32; shape.iter().product()]))?.into_dyn())
        };
        Ok((zeros()?, zeros()?))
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
        let tokens = Tensor::from_array(([1usize, 1], vec![i32::try_from(*token)?]))?;
        let offset = Tensor::from_array(([1usize], vec![i32::try_from(offset)?]))?;
        let mut out = self.decoder.run(ort::inputs![
            "tokens" => tokens,
            "offset" => offset,
            "self_k" => cache.0,
            "self_v" => cache.1,
            "cross_k" => &cross.0,
            "cross_v" => &cross.1,
        ])?;
        let logits = take(&mut out, "logits")?;
        let cache = (take(&mut out, "new_self_k")?, take(&mut out, "new_self_v")?);
        Ok((logits, cache))
    }

    fn argmax(&mut self, logits: &Self::Logits) -> anyhow::Result<Self::Token> {
        let (_, data) = logits.try_extract_tensor::<f32>()?;
        Ok(u32::try_from(argmax(data))?)
    }

    fn read_token(&mut self, token: &Self::Token) -> anyhow::Result<u32> {
        Ok(*token)
    }

    fn sync(&mut self) -> anyhow::Result<()> {
        Ok(()) // `Session::run` is synchronous and returns host memory.
    }

    fn cross_to_host(&mut self, cross: &Self::Cross) -> anyhow::Result<(Vec<f32>, Vec<f32>)> {
        Ok((
            cross.0.try_extract_tensor::<f32>()?.1.to_vec(),
            cross.1.try_extract_tensor::<f32>()?.1.to_vec(),
        ))
    }
}
