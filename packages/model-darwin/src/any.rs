//! [`AnyModel`]: any package of this crate, loaded by its manifest's architecture.

use std::path::Path;

use transcribe_core::{Audio, ModelInfo, TranscribeOptions, Transcriber, Transcript};

use crate::{
    Cohere, CohereError, CohereOptions, ComputeUnits, Nemotron, NemotronError, NemotronOptions,
    Package, PackageError, Parakeet, ParakeetError, ParakeetOptions, Stats, Whisper, WhisperError,
    WhisperOptions, cohere, nemotron, parakeet, whisper,
};

/// Options shared by every architecture; each model maps them to its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoadOptions {
    /// Run every model once while loading.
    pub warmup: bool,
    /// Run every model on these compute units instead of the ones the package records.
    pub compute_units: Option<ComputeUnits>,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            warmup: true,
            compute_units: None,
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum AnyError {
    #[error(transparent)]
    Package(#[from] PackageError),
    #[error(transparent)]
    Whisper(#[from] WhisperError),
    #[error(transparent)]
    Parakeet(#[from] ParakeetError),
    #[error(transparent)]
    Nemotron(#[from] NemotronError),
    #[error(transparent)]
    Cohere(#[from] CohereError),
    #[error("architecture `{0}` is not supported by this crate")]
    Architecture(String),
}

/// A loaded model of any architecture this crate supports.
#[derive(Debug)]
pub enum AnyModel {
    Whisper(Whisper),
    Parakeet(Parakeet),
    Nemotron(Nemotron),
    Cohere(Cohere),
}

impl AnyModel {
    /// Loads the package in `dir` with the implementation for its architecture.
    pub fn load(dir: impl AsRef<Path>, options: LoadOptions) -> Result<Self, AnyError> {
        let package = Package::open(dir)?;
        match package.manifest().architecture.as_str() {
            whisper::ARCHITECTURE => Ok(Self::Whisper(Whisper::from_package(
                package,
                WhisperOptions {
                    warmup: options.warmup,
                    compute_units: options.compute_units,
                    ..WhisperOptions::default()
                },
            )?)),
            parakeet::ARCHITECTURE => Ok(Self::Parakeet(Parakeet::from_package(
                package,
                ParakeetOptions {
                    warmup: options.warmup,
                    compute_units: options.compute_units,
                    ..ParakeetOptions::default()
                },
            )?)),
            nemotron::ARCHITECTURE => Ok(Self::Nemotron(Nemotron::from_package(
                package,
                NemotronOptions {
                    warmup: options.warmup,
                    compute_units: options.compute_units,
                },
            )?)),
            cohere::ARCHITECTURE => Ok(Self::Cohere(Cohere::from_package(
                package,
                CohereOptions {
                    warmup: options.warmup,
                    compute_units: options.compute_units,
                },
            )?)),
            other => Err(AnyError::Architecture(other.to_owned())),
        }
    }

    pub fn architecture(&self) -> &'static str {
        match self {
            Self::Whisper(_) => whisper::ARCHITECTURE,
            Self::Parakeet(_) => parakeet::ARCHITECTURE,
            Self::Nemotron(_) => nemotron::ARCHITECTURE,
            Self::Cohere(_) => cohere::ARCHITECTURE,
        }
    }

    /// Timings of the last transcription.
    pub fn stats(&self) -> Stats {
        match self {
            Self::Whisper(m) => m.stats(),
            Self::Parakeet(m) => m.stats(),
            Self::Nemotron(m) => m.stats(),
            Self::Cohere(m) => m.stats(),
        }
    }
}

impl Transcriber for AnyModel {
    type Error = AnyError;

    fn info(&self) -> &ModelInfo {
        match self {
            Self::Whisper(m) => m.info(),
            Self::Parakeet(m) => m.info(),
            Self::Nemotron(m) => m.info(),
            Self::Cohere(m) => m.info(),
        }
    }

    fn transcribe(
        &mut self,
        audio: Audio<'_>,
        options: &TranscribeOptions,
    ) -> Result<Transcript, AnyError> {
        match self {
            Self::Whisper(m) => Ok(m.transcribe(audio, options)?),
            Self::Parakeet(m) => Ok(m.transcribe(audio, options)?),
            Self::Nemotron(m) => Ok(m.transcribe(audio, options)?),
            Self::Cohere(m) => Ok(m.transcribe(audio, options)?),
        }
    }
}
