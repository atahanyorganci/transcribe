//! [`AnyModel`]: any package of this crate, loaded by its manifest's architecture, and its
//! streams ([`AnyStream`]).

use std::path::Path;

use transcribe_core::{
    Audio, ModelInfo, Retranscribe, StreamOptions, StreamUpdate, StreamingTranscriber,
    TranscribeOptions, Transcriber, Transcript, TranscriptionStream,
};

use crate::{
    Cohere, CohereError, CohereOptions, ComputeUnits, Nemotron, NemotronError, NemotronOptions,
    Package, PackageError, Parakeet, ParakeetError, ParakeetOptions, Stats, Whisper, WhisperError,
    WhisperOptions, cohere, nemotron, nemotron::NemotronStream, parakeet, whisper,
};

/// Options shared by every architecture; each model maps them to its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoadOptions {
    /// Run every model once while loading.
    pub warmup: bool,
    /// Run every model on these compute units instead of the ones the package records.
    pub compute_units: Option<ComputeUnits>,
    /// Keep one CPU core busy while transcribing, so the CPU's clocks are up when its share
    /// of the work runs (front end, decoding or sampling between Neural Engine calls): after
    /// the machine idled, transcriptions are up to 1.3× faster, for the energy of the busy
    /// core (decision `DARWIN-0003`, lesson `REC-L-0005`).
    pub boost: bool,
    /// Input lengths kept loaded at once by models with several (Parakeet, Whisper,
    /// Cohere): 1 by default (decision `DARWIN-0005`).
    pub loaded_lengths: usize,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            warmup: true,
            compute_units: None,
            boost: true,
            loaded_lengths: 1,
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
                    boost: options.boost,
                    loaded_lengths: options.loaded_lengths,
                    ..WhisperOptions::default()
                },
            )?)),
            parakeet::ARCHITECTURE => Ok(Self::Parakeet(Parakeet::from_package(
                package,
                ParakeetOptions {
                    warmup: options.warmup,
                    compute_units: options.compute_units,
                    boost: options.boost,
                    loaded_lengths: options.loaded_lengths,
                    ..ParakeetOptions::default()
                },
            )?)),
            nemotron::ARCHITECTURE => Ok(Self::Nemotron(Nemotron::from_package(
                package,
                NemotronOptions {
                    warmup: options.warmup,
                    compute_units: options.compute_units,
                    boost: options.boost,
                },
            )?)),
            cohere::ARCHITECTURE => Ok(Self::Cohere(Cohere::from_package(
                package,
                CohereOptions {
                    warmup: options.warmup,
                    compute_units: options.compute_units,
                    boost: options.boost,
                    loaded_lengths: options.loaded_lengths,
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

    /// Whether the model streams natively (Nemotron's architecture: Nemotron 3.5 ASR,
    /// Parakeet realtime EOU) rather than by re-transcription ([`Retranscribe`]).
    pub fn streams_natively(&self) -> bool {
        matches!(self, Self::Nemotron(_))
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

    fn prepare(&mut self, duration: std::time::Duration) -> Result<(), AnyError> {
        match self {
            Self::Whisper(m) => Ok(m.prepare(duration)?),
            Self::Parakeet(m) => Ok(m.prepare(duration)?),
            Self::Nemotron(m) => Ok(m.prepare(duration)?),
            Self::Cohere(m) => Ok(m.prepare(duration)?),
        }
    }
}

impl StreamingTranscriber for AnyModel {
    type Stream<'a> = AnyStream<'a>;

    /// The model's stream: native for Nemotron's architecture, [`Retranscribe`] for the
    /// others.
    fn stream(&mut self, options: &StreamOptions) -> Result<AnyStream<'_>, AnyError> {
        Ok(match self {
            Self::Whisper(m) => AnyStream::Whisper(m.stream(options)?),
            Self::Parakeet(m) => AnyStream::Parakeet(m.stream(options)?),
            Self::Nemotron(m) => AnyStream::Nemotron(Box::new(m.stream(options)?)),
            Self::Cohere(m) => AnyStream::Cohere(m.stream(options)?),
        })
    }
}

/// A stream of an [`AnyModel`].
#[derive(Debug)]
pub enum AnyStream<'a> {
    Whisper(Retranscribe<'a, Whisper>),
    Parakeet(Retranscribe<'a, Parakeet>),
    /// Boxed: a native stream carries its encoder caches and decoder state.
    Nemotron(Box<NemotronStream<'a>>),
    Cohere(Retranscribe<'a, Cohere>),
}

impl TranscriptionStream for AnyStream<'_> {
    type Error = AnyError;

    fn push(&mut self, audio: Audio<'_>) -> Result<StreamUpdate, AnyError> {
        match self {
            Self::Whisper(s) => Ok(s.push(audio)?),
            Self::Parakeet(s) => Ok(s.push(audio)?),
            Self::Nemotron(s) => Ok(s.push(audio)?),
            Self::Cohere(s) => Ok(s.push(audio)?),
        }
    }

    fn finish(self) -> Result<Transcript, AnyError> {
        match self {
            Self::Whisper(s) => Ok(s.finish()?),
            Self::Parakeet(s) => Ok(s.finish()?),
            Self::Nemotron(s) => Ok(s.finish()?),
            Self::Cohere(s) => Ok(s.finish()?),
        }
    }
}
