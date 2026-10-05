//! Cohere Transcribe (14 languages) on Core ML, from packages exported by
//! `transcribe-export cohere` (`packages/models`).
//!
//! The package's architecture is `cohere-asr`, its vocabulary `sentencepiece` (with byte
//! fallback and special tokens), and its Core ML models a front end, the FastConformer
//! encoder in segments of layers (one function per audio length, [`Config::audio_buckets`])
//! and a stateful Transformer decoder that runs one token per call. Audio over 30 s is cut
//! into chunks of at most 35 s at quiet points, as the reference does. The model has no
//! language detection: a request without a language is transcribed in English. It has no
//! timestamps: each chunk is one segment.
//!
//! Decoding is specified in `packages/model-darwin/docs/spec/cohere-decoding.md`;
//! `transcribe_models.cohere.Cohere` (Python) implements the same rules, and the tests
//! reproduce its transcripts token for token.

mod config;
mod model;

use std::{path::Path, sync::Mutex, time::Duration};

use transcribe_core::{
    Audio, AudioError, ModelInfo, Retranscribe, Segment, StreamOptions, StreamingTranscriber, Task,
    TranscribeOptions, Transcriber, Transcript,
};

use self::model::Model;
pub use self::{
    config::{Config, Dims},
    model::{COREML_VERSION, COREML_VERSIONS},
};
use crate::{
    ComputeUnits, Stats,
    common::Boost,
    package::{Package, PackageError},
    parakeet::{Vocab, VocabError},
};

/// `architecture` of Cohere Transcribe packages.
pub const ARCHITECTURE: &str = "cohere-asr";

#[derive(Debug, thiserror::Error)]
pub enum CohereError {
    #[error(transparent)]
    CoreMl(#[from] transcribe_coreml::Error),
    #[error(transparent)]
    Audio(#[from] AudioError),
    #[error(transparent)]
    Package(#[from] PackageError),
    #[error("parsing the vocabulary: {0}")]
    Vocab(#[from] VocabError),
    #[error("unsupported model: {0}")]
    Unsupported(String),
    #[error("language `{0}` is not supported by this model")]
    UnsupportedLanguage(String),
    #[error("Cohere Transcribe transcribes only; translation is not supported")]
    TranslateUnsupported,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CohereOptions {
    /// Run every model once while loading (every audio length), so the first transcription
    /// doesn't pay for setting them up on their devices.
    pub warmup: bool,
    /// Run every model on these compute units instead of the ones the package records.
    pub compute_units: Option<ComputeUnits>,
    /// Keep one CPU core busy while transcribing, so the CPU's clocks are up when its share
    /// of the work runs (front end, decoding or sampling between Neural Engine calls): after
    /// the machine idled, transcriptions are up to 1.3× faster, for the energy of the busy
    /// core (decision `DARWIN-0003`, lesson `REC-L-0005`).
    pub boost: bool,
    /// Input lengths kept loaded at once (at least 1): each holds its own Neural Engine copy
    /// of the weights, so with 1 a transcription at another length drops the loaded one and
    /// loads its own (0.15–0.9 s, hidden by [`transcribe_core::Transcriber::prepare`] while
    /// the user speaks); with more, memory grows by a copy per length (decision
    /// `DARWIN-0005`).
    pub loaded_lengths: usize,
}

impl Default for CohereOptions {
    fn default() -> Self {
        Self {
            warmup: true,
            compute_units: None,
            boost: true,
            loaded_lengths: 1,
        }
    }
}

/// A loaded Cohere Transcribe model; a `Send + Sync` handle to its Core ML models.
pub struct Cohere {
    config: Config,
    info: ModelInfo,
    vocab: Vocab,
    boost: bool,
    /// `Model` is `Send`, not `Sync`: the mutex is only ever taken through `&mut`.
    model: Mutex<Model>,
    stats: Stats,
}

impl std::fmt::Debug for Cohere {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Cohere")
            .field("info", &self.info)
            .finish_non_exhaustive()
    }
}

impl Cohere {
    /// Loads the package in `dir` (e.g. `models/cohere-transcribe-03-2026`).
    pub fn load(dir: impl AsRef<Path>, options: CohereOptions) -> Result<Self, CohereError> {
        Self::from_package(Package::open(dir)?, options)
    }

    pub fn from_package(package: Package, options: CohereOptions) -> Result<Self, CohereError> {
        let manifest = package.manifest();
        if manifest.architecture != ARCHITECTURE {
            return Err(CohereError::Unsupported(format!(
                "architecture `{}` (expected `{ARCHITECTURE}`)",
                manifest.architecture
            )));
        }
        let config: Config = package.config()?;
        let vocab = Vocab::parse(&String::from_utf8_lossy(
            &package.vocabulary("sentencepiece")?,
        ))?
        .with_special(config.special_tokens.iter().copied());
        let info = ModelInfo {
            name: manifest.name.clone(),
            sample_rate: config.sample_rate,
            languages: config.languages.clone(),
            translate: false,
        };
        let model = Model::load(&package, config.clone(), &options)?;
        Ok(Self {
            config,
            info,
            vocab,
            boost: options.boost,
            model: Mutex::new(model),
            stats: Stats::default(),
        })
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    pub fn vocab(&self) -> &Vocab {
        &self.vocab
    }

    /// Timings of the last transcription.
    pub fn stats(&self) -> Stats {
        self.stats
    }
}

impl Transcriber for Cohere {
    type Error = CohereError;

    fn info(&self) -> &ModelInfo {
        &self.info
    }

    /// See the module documentation. `language` defaults to `config.default_language`
    /// (English); the model can't detect it. `timestamps` doesn't change the segments (one
    /// per chunk); `max_tokens_per_segment` doesn't apply.
    fn transcribe(
        &mut self,
        audio: Audio<'_>,
        options: &TranscribeOptions,
    ) -> Result<Transcript, CohereError> {
        audio.require_sample_rate(self.config.sample_rate)?;
        if options.task == Task::Translate {
            return Err(CohereError::TranslateUnsupported);
        }
        let language = options
            .language
            .clone()
            .unwrap_or_else(|| self.config.default_language.clone());
        let prompt = self
            .config
            .prompts
            .get(&language)
            .cloned()
            .ok_or_else(|| CohereError::UnsupportedLanguage(language.clone()))?;
        let samples = audio.samples();
        let rate = f64::from(self.config.sample_rate);
        let model = self
            .model
            .get_mut()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let chunks = self.config.chunks(samples);
        let first = chunks.first().map_or(0, |&(start, end)| end - start);
        let _boost = Boost::start(self.boost && model.boost_useful(), model.boost_delay(first));
        let mut stats = Stats::default();
        let mut segments = Vec::new();
        for (start, end) in chunks {
            let output = model.chunk(&samples[start..end], &prompt)?;
            stats.add(&output.stats);
            stats.tokens += output.tokens.len();
            let text = self.vocab.decode(&output.tokens).trim().to_owned();
            if !text.is_empty() {
                segments.push(Segment {
                    start: Duration::from_secs_f64(start as f64 / rate),
                    end: Duration::from_secs_f64(end as f64 / rate),
                    text,
                    tokens: output.tokens,
                });
            }
        }
        self.stats = stats;
        let separator = if self.config.no_space_languages.contains(&language) {
            ""
        } else {
            " "
        };
        let text = segments
            .iter()
            .map(|s| s.text.as_str())
            .collect::<Vec<_>>()
            .join(separator);
        Ok(Transcript {
            text,
            language: Some(language),
            segments,
        })
    }

    /// Runs the front end and encoder that a transcription of `duration` would start with
    /// on silence, and one decoder step (Neural Engine functions slow down within seconds
    /// of idling, each on its own; decision `REC-0027`).
    fn prepare(&mut self, duration: Duration) -> Result<(), CohereError> {
        let samples = (duration.as_secs_f64() * f64::from(self.config.sample_rate)) as usize;
        let prompt = self
            .config
            .prompts
            .get(&self.config.default_language)
            .cloned()
            .unwrap_or_default();
        self.model
            .get_mut()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .prepare(samples, &prompt)
    }
}

impl StreamingTranscriber for Cohere {
    type Stream<'a> = Retranscribe<'a, Self>;

    /// An offline model's stream ([`Retranscribe`]): the audio after the last commit is
    /// transcribed again, with timestamps, once per [`StreamOptions::latency`] of new audio
    /// (default 1 s), and segments two passes agree on are committed. Cohere has no timestamps: a pass is one segment per
    /// 35 s chunk, so nothing commits before the audio passes a chunk boundary.
    fn stream(&mut self, options: &StreamOptions) -> Result<Retranscribe<'_, Self>, CohereError> {
        Ok(Retranscribe::new(self, options))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> Config {
        serde_json::from_value(serde_json::json!({
            "sample_rate": 16000, "hop_length": 160, "subsampling": 8, "coreml_version": 1,
            "dims": {"n_mels": 128, "d_model": 1280, "n_layers": 48, "n_heads": 8, "ff_dim": 5120,
                "conv_kernel": 9, "subsampling_channels": 256, "dec_model": 1024, "dec_layers": 8,
                "dec_heads": 8, "dec_ff_dim": 4096, "dec_positions": 1024, "vocab_size": 16384},
            "audio_buckets": [160000, 320000, 560000], "max_frames": 438, "encoder_segments": 4,
            "max_clip": 560000, "search": 80000, "energy_window": 1600, "eos": 3,
            "special_tokens": [0, 1, 2, 3], "prompts": {"en": [13764, 7]}, "languages": ["en"],
            "default_language": "en", "no_space_languages": ["ja", "zh"]
        }))
        .unwrap()
    }

    #[test]
    fn chunks_follow_the_reference() {
        // The Python decoder's tests check the same cases.
        let c = config();
        assert_eq!(c.chunks(&vec![0.5; 480_000]), [(0, 480_000)]); // 30 s: one chunk
        // 62 s of constant signal: every window ties, so the first of the search range wins
        // (30 s); the rest fits one chunk.
        let chunks = c.chunks(&vec![0.5; 992_000]);
        assert_eq!(chunks, [(0, 480_000), (480_000, 992_000)]);
        // A quiet stretch in the search range is where the chunk ends.
        let mut speech = vec![0.5f32; 992_000];
        speech[520_000..521_600].fill(0.0);
        assert_eq!(c.chunks(&speech)[0], (0, 520_000));
    }

    #[test]
    fn valid_frames_match_the_reference() {
        let c = config();
        // JFK (176,000 samples): 1,100 feature frames, 138 encoder frames.
        assert_eq!(c.valid_frames(176_000), 138);
        assert_eq!(c.valid_frames(560_000), 438);
        assert_eq!(c.valid_frames(100), 0);
    }
}
