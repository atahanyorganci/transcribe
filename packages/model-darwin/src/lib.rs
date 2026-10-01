//! [`transcribe_core::Transcriber`] implementations for Apple silicon, running models
//! exported from Python as MLX functions (`.mlxfn`) through [`transcribe_mlx`].
//!
//! Models are distributed as [`package`]s: a manifest plus separate configuration,
//! vocabulary, weights (safetensors) and computation graphs (`.mlxfn`, per device and MLX
//! version), specified in `docs/spec/model-package.md` (repository root). The crate's
//! contract is `packages/model-darwin/docs/SPEC.md`.
//!
//! - [`Whisper`]: OpenAI Whisper (tiny … large-v3-turbo), exported with
//!   `transcribe-export whisper` (`packages/model-mlx`).
//!
//! Models are `Send + Sync` handles: their graphs live on the MLX thread
//! ([`transcribe_mlx::runtime`]), because MLX binds streams to threads and exported graphs
//! refer to the streams they were traced on.
//!
//! The crate is empty on targets other than macOS.

#![cfg(target_os = "macos")]

pub mod package;
pub mod whisper;

pub use package::{Package, PackageError};
pub use transcribe_mlx::Device;
pub use whisper::{DEFAULT_CACHE_LIMIT, Stats, Whisper, WhisperError, WhisperOptions};
