//! [`AnyModel`]: any package of this crate, loaded by its manifest's architecture.

use std::path::Path;

use transcribe_core::{Audio, ModelInfo, TranscribeOptions, Transcriber, Transcript};

use crate::{
    ComputeUnits, DEFAULT_CACHE_LIMIT, Device, Package, PackageError, Parakeet, ParakeetError,
    ParakeetOptions, Stats, Whisper, WhisperError, WhisperOptions, package::Runtime, parakeet,
    whisper,
};

/// Options shared by every architecture; each model maps them to its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoadOptions {
    /// Parakeet runs on the GPU only.
    pub device: Device,
    pub compile: bool,
    pub warmup: bool,
    pub track_memory: bool,
    pub cache_limit: Option<usize>,
    /// Core ML packages: run every model on these compute units instead of the package's.
    pub compute_units: Option<ComputeUnits>,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            device: Device::Gpu,
            compile: true,
            warmup: true,
            track_memory: false,
            cache_limit: Some(DEFAULT_CACHE_LIMIT),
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
    #[error("architecture `{0}` is not supported by this crate")]
    Architecture(String),
    #[error("{0} runs on the GPU only")]
    Device(String),
}

/// A loaded model of any architecture this crate supports.
#[derive(Debug)]
pub enum AnyModel {
    Whisper(Whisper),
    Parakeet(Parakeet),
}

impl AnyModel {
    /// Loads the package in `dir` with the implementation for its architecture.
    pub fn load(dir: impl AsRef<Path>, options: LoadOptions) -> Result<Self, AnyError> {
        let package = Package::open(dir)?;
        match package.manifest().architecture.as_str() {
            whisper::ARCHITECTURE => Ok(Self::Whisper(Whisper::from_package(
                package,
                WhisperOptions {
                    device: options.device,
                    compile: options.compile,
                    warmup: options.warmup,
                    track_memory: options.track_memory,
                    cache_limit: options.cache_limit,
                    compute_units: options.compute_units,
                    ..WhisperOptions::default()
                },
            )?)),
            parakeet::ARCHITECTURE
                if options.device != Device::Gpu && package.runtime() == Runtime::Mlx =>
            {
                Err(AnyError::Device(package.manifest().name.clone()))
            }
            parakeet::ARCHITECTURE => Ok(Self::Parakeet(Parakeet::from_package(
                package,
                ParakeetOptions {
                    compile: options.compile,
                    warmup: options.warmup,
                    track_memory: options.track_memory,
                    cache_limit: options.cache_limit,
                    compute_units: options.compute_units,
                    ..ParakeetOptions::default()
                },
            )?)),
            other => Err(AnyError::Architecture(other.to_owned())),
        }
    }

    pub fn architecture(&self) -> &'static str {
        match self {
            Self::Whisper(_) => whisper::ARCHITECTURE,
            Self::Parakeet(_) => parakeet::ARCHITECTURE,
        }
    }

    /// Timings of the last transcription.
    pub fn stats(&self) -> Stats {
        match self {
            Self::Whisper(m) => m.stats(),
            Self::Parakeet(m) => m.stats(),
        }
    }

    /// Returns the buffers MLX keeps for reuse (process-wide) to the system.
    pub fn release_memory(&self) -> Result<(), AnyError> {
        match self {
            Self::Whisper(m) => Ok(m.release_memory()?),
            Self::Parakeet(m) => Ok(m.release_memory()?),
        }
    }
}

impl Transcriber for AnyModel {
    type Error = AnyError;

    fn info(&self) -> &ModelInfo {
        match self {
            Self::Whisper(m) => m.info(),
            Self::Parakeet(m) => m.info(),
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
        }
    }
}
