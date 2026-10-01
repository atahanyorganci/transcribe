//! [`transcribe_core::Transcriber`] implementations for Apple silicon, running models
//! exported from Python as MLX functions (`.mlxfn`) through [`transcribe_mlx`], or as Core
//! ML models (`.mlmodelc`, the Neural Engine) through [`transcribe_coreml`].
//!
//! Models are distributed as [`package`]s: a manifest plus separate configuration,
//! vocabulary, weights (safetensors) and computation graphs (`.mlxfn`, per device and MLX
//! version), or compiled Core ML models instead of weights and graphs; specified in
//! `docs/spec/model-package.md` (repository root). The package picks the runtime. The
//! crate's contract is `packages/model-darwin/docs/SPEC.md`.
//!
//! - [`Whisper`]: OpenAI Whisper (tiny … large-v3-turbo), exported with
//!   `transcribe-export whisper` (`packages/model-mlx`).
//! - [`Parakeet`]: NVIDIA Parakeet TDT 0.6B v2 and v3, GPU only, exported with
//!   `transcribe-export parakeet`.
//!
//! Both also run Core ML packages (`transcribe-export … --coreml`): [`whisper::coreml`],
//! [`parakeet::coreml`].
//!
//! [`AnyModel`] loads a package with the implementation for its architecture.
//!
//! Models are `Send + Sync` handles: MLX graphs live on the MLX thread
//! ([`transcribe_mlx::runtime`]), because MLX binds streams to threads and exported graphs
//! refer to the streams they were traced on; Core ML models have no thread affinity.
//!
//! The crate is empty on targets other than macOS.

#![cfg(target_os = "macos")]

mod any;
mod common;
pub mod package;
pub mod parakeet;
pub mod whisper;

pub use any::{AnyError, AnyModel, LoadOptions};
pub use common::{DEFAULT_CACHE_LIMIT, Stats};
pub use package::{Package, PackageError};
pub use parakeet::{Parakeet, ParakeetError, ParakeetOptions};
pub use transcribe_coreml::ComputeUnits;
pub use transcribe_mlx::Device;
pub use whisper::{Whisper, WhisperError, WhisperOptions};
