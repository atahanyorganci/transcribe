//! [`transcribe_core::Transcriber`] implementations for Apple silicon, running models
//! exported from Python as MLX functions (`.mlxfn`) through [`transcribe_mlx`].
//!
//! - [`Whisper`]: OpenAI Whisper (tiny … large-v3-turbo), exported with
//!   `export/export_whisper.py`.
//!
//! Models are `Send + Sync` handles: their graphs live on the MLX thread
//! ([`transcribe_mlx::runtime`]), because MLX binds streams to threads and exported graphs
//! refer to the streams they were traced on.
//!
//! The crate is empty on targets other than macOS.

#![cfg(target_os = "macos")]

pub mod whisper;

pub use transcribe_mlx::Device;
pub use whisper::{Whisper, WhisperError, WhisperOptions};
