//! Runtime selection among the Burn backends compiled into this binary.
//!
//! Backends are cargo features, and a generic [`Task`] is monomorphized for each enabled
//! one, so there is no dynamic dispatch on the hot path.
//!
//! `metal` and `wgpu` share the same `WgpuRuntime` in Burn 0.21: the shader compiler is
//! chosen at compile time, so enabling `metal` makes every wgpu device compile MSL. The
//! `wgpu` kind is therefore only offered when `metal` is off, and it then means WGSL
//! translated to Metal by wgpu/naga.

use std::fmt;

use anyhow::bail;
use burn::tensor::backend::Backend;
use serde::Serialize;

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum BackendKind {
    /// burn-flex: pure-Rust eager CPU backend.
    Flex,
    /// burn-ndarray: legacy CPU backend (optionally with Accelerate BLAS).
    Ndarray,
    /// burn-cpu: CubeCL CPU runtime (MLIR JIT).
    Cpu,
    /// burn-wgpu with the MSL compiler (`metal` feature).
    Metal,
    /// burn-wgpu with the WGSL compiler (`wgpu` feature without `metal`).
    Wgpu,
}

impl fmt::Display for BackendKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::Flex => "flex",
            Self::Ndarray => "ndarray",
            Self::Cpu => "cpu",
            Self::Metal => "metal",
            Self::Wgpu => "wgpu",
        };
        f.write_str(name)
    }
}

/// Describes the backend configuration a result was produced with.
#[derive(Clone, Debug, Serialize)]
pub struct BackendInfo {
    pub kind: BackendKind,
    /// `Backend::name` for the selected device.
    pub name: String,
    /// Compile-time features that change performance characteristics.
    pub features: Vec<&'static str>,
}

/// Cargo features of this crate that affect how a backend executes.
pub fn features() -> Vec<&'static str> {
    [
        (cfg!(feature = "fusion"), "fusion"),
        (cfg!(feature = "autotune"), "autotune"),
        (cfg!(feature = "flex-amx"), "flex-amx"),
        (cfg!(feature = "accelerate"), "accelerate"),
    ]
    .into_iter()
    .filter_map(|(enabled, name)| enabled.then_some(name))
    .collect()
}

/// Backends compiled into this binary.
pub fn available() -> Vec<BackendKind> {
    [
        (cfg!(feature = "flex"), BackendKind::Flex),
        (cfg!(feature = "ndarray"), BackendKind::Ndarray),
        (cfg!(feature = "cpu"), BackendKind::Cpu),
        (cfg!(feature = "metal"), BackendKind::Metal),
        (
            cfg!(all(feature = "wgpu", not(feature = "metal"))),
            BackendKind::Wgpu,
        ),
    ]
    .into_iter()
    .filter_map(|(enabled, kind)| enabled.then_some(kind))
    .collect()
}

/// Work that can run on any backend.
pub trait Task {
    type Output;

    fn run<B: Backend>(self, device: B::Device, info: BackendInfo) -> anyhow::Result<Self::Output>;
}

#[allow(dead_code)] // unused when no Burn backend feature is enabled
fn start<B: Backend, T: Task>(
    task: T,
    kind: BackendKind,
    device: B::Device,
) -> anyhow::Result<T::Output> {
    let info = BackendInfo {
        kind,
        name: B::name(&device),
        features: features(),
    };
    task.run::<B>(device, info)
}

/// Runs `task` on the backend `kind`, if it was compiled in.
#[cfg_attr(
    not(any(
        feature = "flex",
        feature = "ndarray",
        feature = "cpu",
        feature = "metal",
        feature = "wgpu"
    )),
    allow(unused_variables)
)]
pub fn run<T: Task>(kind: BackendKind, task: T) -> anyhow::Result<T::Output> {
    match kind {
        #[cfg(feature = "flex")]
        BackendKind::Flex => {
            start::<burn::backend::Flex, T>(task, kind, burn::backend::flex::FlexDevice)
        }
        #[cfg(feature = "ndarray")]
        BackendKind::Ndarray => start::<burn::backend::NdArray, T>(task, kind, Default::default()),
        #[cfg(feature = "cpu")]
        BackendKind::Cpu => start::<burn::backend::Cpu, T>(task, kind, Default::default()),
        #[cfg(feature = "metal")]
        BackendKind::Metal => start::<burn::backend::Metal, T>(task, kind, Default::default()),
        #[cfg(all(feature = "wgpu", not(feature = "metal")))]
        BackendKind::Wgpu => start::<burn::backend::Wgpu, T>(task, kind, Default::default()),
        #[allow(unreachable_patterns)]
        other => bail!(
            "backend `{other}` is not compiled in; available: {:?} (see the cargo features of `model`)",
            available()
        ),
    }
}
