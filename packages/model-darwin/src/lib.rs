//! [`transcribe_core::Transcriber`] implementations for Apple silicon, running speech
//! models as compiled Core ML models (`.mlmodelc`, mostly on the Neural Engine) through
//! [`transcribe_coreml`].
//!
//! Models are distributed as [`package`]s: a manifest, the architecture's configuration
//! and vocabulary, and the compiled models with their weights, specified in
//! `docs/spec/model-package.md` (repository root). The crate's contract is
//! `packages/model-darwin/docs/SPEC.md`.
//!
//! - [`Whisper`]: OpenAI Whisper (`tiny.en` … `large-v3-turbo`, `large-v3`), exported with
//!   `transcribe-export whisper` (`packages/models`).
//! - [`Parakeet`]: NVIDIA Parakeet TDT 0.6B v2 and v3, exported with
//!   `transcribe-export parakeet`.
//! - [`Nemotron`]: NVIDIA's cache-aware RNN-T models, Nemotron 3.5 ASR and Parakeet
//!   realtime EOU (offline and streamed), exported with `transcribe-export nemotron`.
//! - [`Cohere`]: Cohere Transcribe, exported with `transcribe-export cohere`.
//!
//! Every model is a [`transcribe_core::StreamingTranscriber`]: Nemotron's architecture
//! streams natively, the others re-transcribe ([`transcribe_core::Retranscribe`]).
//! [`AnyModel`] loads a package with the implementation for its architecture. Models are
//! `Send + Sync` handles; Core ML has no thread affinity.
//!
//! The crate is empty on targets other than macOS.

#![cfg(target_os = "macos")]

mod any;
pub mod cohere;
mod common;
mod native_decoder;
pub mod nemotron;
pub mod package;
pub mod parakeet;
pub mod profile;
mod transducer;
pub mod whisper;

pub use any::{AnyError, AnyModel, AnyStream, LoadOptions};
pub use cohere::{Cohere, CohereError, CohereOptions};
pub use common::Stats;
pub use native_decoder::NativeDecoderError;
pub use nemotron::{Nemotron, NemotronError, NemotronOptions, NemotronStream};
pub use package::{Package, PackageError};
pub use parakeet::{Parakeet, ParakeetError, ParakeetOptions};
pub use transcribe_coreml::ComputeUnits;
pub use whisper::{Whisper, WhisperError, WhisperOptions};
