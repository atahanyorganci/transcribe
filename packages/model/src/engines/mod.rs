//! [`Engine`](crate::engine::Engine) implementations, one per export route.
//!
//! | Spec (`route:target`)              | Artifact                                  | Feature          |
//! | ---------------------------------- | ----------------------------------------- | ---------------- |
//! | `burn:{flex,ndarray,cpu,metal,wgpu}` | burn-onnx codegen (build time)          | backend features |
//! | `ort:{cpu,coreml-*,webgpu}`        | `onnx/<model>[-manual-attn]/*.onnx`       | `engine-ort`     |
//! | `tract:cpu`                        | `onnx/<model>/*.onnx`                     | `engine-tract`   |
//! | `aoti:{cpu,mps}`                   | `torch/aoti/<model>/<device>/*.pt2`       | `engine-torch`   |
//! | `torchscript:{cpu,mps}`            | `torch/torchscript/<model>/<device>/*.pt` | `engine-torch`   |
//! | `mlx:{gpu,cpu}[-compiled]`         | `mlx/<model>/<device>/*.mlxfn`            | `engine-mlx`     |
//! | `coreml:{all,gpu,ane,cpu}`         | `coreml/<model>/fp32/*.mlmodelc`          | `engine-coreml`  |
//! | `executorch:{xnnpack,coreml,mps,portable}` | `executorch/<model>/<delegate>/*.pte` | `engine-executorch` |

use std::{
    path::{Path, PathBuf},
    str::FromStr,
};

use ::burn::tensor::backend::Backend;
use anyhow::bail;
use serde_json::Value;

use crate::{
    backend::{self, BackendInfo, BackendKind, Task},
    fixtures::Fixture,
    harness::{self, Options},
};

pub mod burn;
#[cfg(feature = "engine-coreml")]
pub mod coreml;
#[cfg(feature = "engine-executorch")]
pub mod executorch;
#[cfg(feature = "engine-mlx")]
pub mod mlx;
#[cfg(feature = "engine-ort")]
pub mod ort;
#[cfg(feature = "engine-torch")]
pub mod torch;
#[cfg(feature = "engine-tract")]
pub mod tract;

/// `route:target`, e.g. `ort:coreml-all`, `burn:metal`, `mlx:gpu-compiled`.
#[derive(Clone, Debug)]
pub struct Spec {
    pub route: String,
    pub target: String,
}

impl FromStr for Spec {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> anyhow::Result<Self> {
        let (route, target) = s.split_once(':').unwrap_or((s, ""));
        Ok(Self {
            route: route.to_owned(),
            target: target.to_owned(),
        })
    }
}

/// Root of generated artifacts (`packages/model/artifacts`).
pub fn artifacts_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("artifacts")
}

/// Default artifact location for a route.
pub fn default_artifact(spec: &Spec) -> PathBuf {
    let model = env!("WHISPER_MODEL");
    let root = artifacts_dir();
    let device = spec.target.split('-').next().unwrap_or_default();
    match spec.route.as_str() {
        "aoti" | "torchscript" => root
            .join("torch")
            .join(&spec.route)
            .join(model)
            .join(device),
        "mlx" => root.join("mlx").join(model).join(device),
        "coreml" => root.join("coreml").join(model).join("fp32"),
        "executorch" => root.join("executorch").join(model).join(&spec.target),
        _ => root.join("onnx").join(model),
    }
}

struct BurnBench<'a> {
    fixture: &'a Fixture,
    options: &'a Options,
}

impl Task for BurnBench<'_> {
    type Output = Vec<Value>;

    fn run<B: Backend>(self, device: B::Device, info: BackendInfo) -> anyhow::Result<Vec<Value>> {
        let dims = self.fixture.meta.dims;
        let variant = self.options.variant.clone();
        harness::bench(
            || Ok(burn::BurnEngine::<B>::new(dims, &device, info, variant)),
            self.fixture,
            self.options,
        )
    }
}

/// Benchmarks the engine described by `spec` (artifact defaults to [`default_artifact`]).
#[allow(unused_variables)]
pub fn bench(
    spec: &Spec,
    artifact: Option<&Path>,
    fixture: &Fixture,
    options: &Options,
) -> anyhow::Result<Vec<Value>> {
    let artifact = artifact.map_or_else(|| default_artifact(spec), Path::to_path_buf);
    let dims = fixture.meta.dims;
    match spec.route.as_str() {
        "burn" => {
            let kind = <BackendKind as clap::ValueEnum>::from_str(&spec.target, true)
                .map_err(|e| anyhow::anyhow!("unknown Burn backend `{}`: {e}", spec.target))?;
            backend::run(kind, BurnBench { fixture, options })
        }
        #[cfg(feature = "engine-ort")]
        "ort" => {
            let provider = ort::Provider::parse(&spec.target)?;
            let export = artifact.file_name().unwrap_or_default().to_owned();
            let cache = artifacts_dir()
                .join("ort-coreml-cache")
                .join(export)
                .join(&spec.target);
            harness::bench(
                || ort::OrtEngine::new(&artifact, provider, dims, &cache),
                fixture,
                options,
            )
        }
        #[cfg(feature = "engine-tract")]
        "tract" => harness::bench(
            || tract::TractEngine::new(&artifact, dims),
            fixture,
            options,
        ),
        #[cfg(feature = "engine-torch")]
        "aoti" | "torchscript" => {
            let kind = if spec.route == "aoti" {
                torch::Kind::Aoti
            } else {
                torch::Kind::TorchScript
            };
            harness::bench(
                || torch::TorchEngine::new(&artifact, kind, &spec.target, dims),
                fixture,
                options,
            )
        }
        #[cfg(feature = "engine-mlx")]
        "mlx" => {
            let (device, compiled) = match spec.target.as_str() {
                "gpu" => (mlx::Device::Gpu, false),
                "cpu" => (mlx::Device::Cpu, false),
                "gpu-compiled" => (mlx::Device::Gpu, true),
                "cpu-compiled" => (mlx::Device::Cpu, true),
                other => bail!("unknown MLX target `{other}`"),
            };
            harness::bench(
                || mlx::MlxEngine::new(&artifact, device, compiled, dims),
                fixture,
                options,
            )
        }
        #[cfg(feature = "engine-coreml")]
        "coreml" => {
            let units = coreml::Units::parse(&spec.target)?;
            harness::bench(
                || coreml::CoreMlEngine::new(&artifact, units, dims),
                fixture,
                options,
            )
        }
        #[cfg(feature = "engine-executorch")]
        "executorch" => harness::bench(
            || executorch::EtEngine::new(&artifact, dims),
            fixture,
            options,
        ),
        other => bail!("engine route `{other}` is unknown or not compiled in (see engines/mod.rs)"),
    }
}
