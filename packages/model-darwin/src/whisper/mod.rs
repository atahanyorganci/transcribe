//! OpenAI Whisper on Core ML, from packages ([`crate::package`]) exported by
//! `transcribe-export whisper` (`packages/models`).
//!
//! The package's architecture is `whisper`, its vocabulary `tiktoken`, and its Core ML
//! models a front end, an encoder (one function per window length) and a stateful decoder
//! that takes one token per call. Whisper's suppression and timestamp rules run on the host
//! ([`sample`]).
//!
//! With [`TranscribeOptions::timestamps`] (the default), audio is decoded like
//! `whisper.transcribe` with greedy decoding: segments come from timestamp tokens, each
//! window starts where the last complete segment ended, and likely-silent windows are
//! skipped (see [`segments`]). Without, audio is split into fixed 30 s windows decoded like
//! `whisper.decode` without timestamps, one segment each. On a multilingual model the
//! language is detected from the first window unless given.
//!
//! `transcribe_models.whisper.Whisper` (Python) implements the same decoding; the tests
//! reproduce its transcripts token for token. The rules are specified in
//! `packages/model-darwin/docs/spec/whisper-decoding.md`.

mod config;
mod model;
pub mod segments;
mod vocab;

use std::{path::Path, sync::Mutex, time::Duration};

use transcribe_core::{
    Audio, AudioError, ModelInfo, Retranscribe, Segment, StreamOptions, StreamingTranscriber, Task,
    TranscribeOptions, Transcriber, Transcript,
};

use self::model::Model;
pub use self::{
    config::{Config, Dims, SpecialTokens},
    model::{COREML_VERSION, COREML_VERSIONS, SamplerState, sample},
    vocab::{Vocab, VocabError},
};
use crate::{
    ComputeUnits, Stats,
    common::Boost,
    package::{Package, PackageError},
};

/// `architecture` of Whisper packages.
pub const ARCHITECTURE: &str = "whisper";

#[derive(Debug, thiserror::Error)]
pub enum WhisperError {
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
    #[error("translation is not supported by English-only models")]
    TranslateUnsupported,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WhisperOptions {
    /// Run every model once while loading, so the first transcription doesn't pay for
    /// setting them up on their devices.
    pub warmup: bool,
    /// Encode windows shorter than 30 s at the shortest length the package has that holds
    /// them (10 or 20 s, [`Config::audio_buckets`]) instead of padding them to 30 s, as
    /// whisper.cpp's `audio_ctx` does: up to 2.3× faster on short audio. Packages have the
    /// short lengths only for large-v3 and large-v3-turbo, whose word error rate doesn't
    /// rise; smaller models decode short windows again and again (decision `REC-0016`,
    /// `docs/decisions/REC-0016-short-window-models.md` at the repository root).
    pub short_windows: bool,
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

impl Default for WhisperOptions {
    fn default() -> Self {
        Self {
            warmup: true,
            short_windows: true,
            compute_units: None,
            boost: true,
            loaded_lengths: 1,
        }
    }
}

/// A loaded Whisper model; a `Send + Sync` handle to its Core ML models.
pub struct Whisper {
    config: Config,
    info: ModelInfo,
    vocab: Vocab,
    boost: bool,
    /// `Model` is `Send`, not `Sync`: the mutex is only ever taken through `&mut`.
    model: Mutex<Model>,
    stats: Stats,
}

/// One decoded window and its timings.
struct WindowOutput {
    language: String,
    /// Sampled tokens, without the prompt and end-of-text.
    tokens: Vec<u32>,
    /// Sum of the sampled tokens' log-probabilities, end-of-text included; NaN when
    /// `no_speech_prob` is at most the no-speech threshold, which makes it irrelevant.
    sum_logprob: f32,
    /// Probability of `<|nospeech|>` after `<|startoftranscript|>`.
    no_speech_prob: f32,
    stats: Stats,
}

impl WindowOutput {
    fn avg_logprob(&self) -> f32 {
        self.sum_logprob / (self.tokens.len() + 1) as f32
    }

    fn is_silence(&self) -> bool {
        self.no_speech_prob > segments::NO_SPEECH_THRESHOLD
            && self.avg_logprob() <= segments::LOGPROB_THRESHOLD
    }
}

/// One window to decode.
struct WindowRequest {
    samples: Vec<f32>,
    language: Option<String>,
    task: Task,
    max_tokens: usize,
    timestamps: bool,
}

impl std::fmt::Debug for Whisper {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Whisper")
            .field("info", &self.info)
            .finish_non_exhaustive()
    }
}

impl Whisper {
    /// Loads the package in `dir` (e.g. `models/whisper-tiny.en`).
    pub fn load(dir: impl AsRef<Path>, options: WhisperOptions) -> Result<Self, WhisperError> {
        Self::from_package(Package::open(dir)?, options)
    }

    pub fn from_package(package: Package, options: WhisperOptions) -> Result<Self, WhisperError> {
        let manifest = package.manifest();
        if manifest.architecture != ARCHITECTURE {
            return Err(WhisperError::Unsupported(format!(
                "architecture `{}` (expected `{ARCHITECTURE}`)",
                manifest.architecture
            )));
        }
        let config: Config = package.config()?;
        let vocab = Vocab::parse(&String::from_utf8_lossy(&package.vocabulary("tiktoken")?))?;
        let info = ModelInfo {
            name: manifest.name.clone(),
            sample_rate: config.sample_rate,
            languages: if config.multilingual {
                config.languages.keys().cloned().collect()
            } else {
                vec!["en".to_owned()]
            },
            translate: config.multilingual,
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

impl Transcriber for Whisper {
    type Error = WhisperError;

    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn transcribe(
        &mut self,
        audio: Audio<'_>,
        options: &TranscribeOptions,
    ) -> Result<Transcript, WhisperError> {
        audio.require_sample_rate(self.config.sample_rate)?;
        if options.task == Task::Translate && !self.config.multilingual {
            return Err(WhisperError::TranslateUnsupported);
        }
        let mut language = match &options.language {
            Some(code) if self.info.languages.contains(code) => Some(code.clone()),
            Some(code) => return Err(WhisperError::UnsupportedLanguage(code.clone())),
            None if !self.config.multilingual => Some("en".to_owned()),
            None => None,
        };
        let max_tokens = options
            .max_tokens_per_segment
            .unwrap_or(self.config.max_tokens);
        let first = samples_len(audio.samples(), self.config.chunk_samples);
        let model = self
            .model
            .get_mut()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let (delay, useful) = (model.boost_delay(first), model.boost_useful());
        let _boost = Boost::start(self.boost && useful, delay);
        self.stats = Stats::default();
        let request = |samples: &[f32], language: &Option<String>, timestamps| WindowRequest {
            samples: samples.to_vec(),
            language: language.clone(),
            task: options.task,
            max_tokens,
            timestamps,
        };
        let samples = audio.samples();
        let mut segments = Vec::new();
        if options.timestamps {
            let hop = self.config.sample_rate as usize / segments::FRAMES_PER_SECOND;
            let window_frames = self.config.chunk_samples / hop;
            let content_frames = samples.len() / hop;
            let mut seek = 0;
            while seek < content_frames {
                let frames = window_frames.min(content_frames - seek);
                let window = &samples[seek * hop..(seek + frames) * hop];
                let output = self.window(request(window, &language, true))?;
                language = Some(output.language.clone());
                if output.is_silence() {
                    seek += frames;
                    continue;
                }
                let (pieces, advance) = segments::split_window(
                    &output.tokens,
                    self.config.tokens.timestamp_begin,
                    seek,
                    frames,
                );
                for piece in pieces {
                    let text = self.vocab.decode(&piece.tokens).trim().to_owned();
                    // Like whisper.transcribe, which clears instantaneous and empty segments.
                    if piece.start != piece.end && !text.is_empty() {
                        segments.push(Segment {
                            start: Duration::from_secs_f64(piece.start),
                            end: Duration::from_secs_f64(piece.end),
                            text,
                            tokens: piece.tokens,
                        });
                    }
                }
                seek += advance;
            }
        } else {
            let rate = f64::from(self.config.sample_rate);
            let chunk = self.config.chunk_samples;
            for (index, window) in samples.chunks(chunk).enumerate() {
                let output = self.window(request(window, &language, false))?;
                language = Some(output.language.clone());
                let start = (index * chunk) as f64 / rate;
                segments.push(Segment {
                    start: Duration::from_secs_f64(start),
                    end: Duration::from_secs_f64(start + window.len() as f64 / rate),
                    text: self.vocab.decode(&output.tokens).trim().to_owned(),
                    tokens: output.tokens,
                });
            }
        }
        Ok(Transcript::from_segments(segments, language))
    }

    /// Runs the front end and encoder that a transcription of `duration` would start with
    /// on silence, and one decoder step (Neural Engine functions slow down within seconds
    /// of idling, each on its own; decision `REC-0027`).
    fn prepare(&mut self, duration: Duration) -> Result<(), WhisperError> {
        let samples = (duration.as_secs_f64() * f64::from(self.config.sample_rate)) as usize;
        let samples = samples.min(self.config.chunk_samples);
        self.model
            .get_mut()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .prepare(samples)
    }
}

impl Whisper {
    /// Decodes one window and adds its timings to [`Whisper::stats`].
    fn window(&mut self, request: WindowRequest) -> Result<WindowOutput, WhisperError> {
        let output = self
            .model
            .get_mut()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .window(request)?;
        self.stats.add(&output.stats);
        self.stats.tokens += output.tokens.len();
        Ok(output)
    }
}

/// Samples of the first window of `samples`: at most a 30 s window.
fn samples_len(samples: &[f32], chunk: usize) -> usize {
    samples.len().min(chunk)
}

/// Most likely language after `<|startoftranscript|>`, from that position's logits; the
/// last of the sorted codes wins ties.
fn best_language(config: &Config, logits: &[f32]) -> String {
    config
        .languages
        .iter()
        .max_by(|a, b| logits[*a.1 as usize].total_cmp(&logits[*b.1 as usize]))
        .map(|(code, _)| code.clone())
        .unwrap_or_else(|| "en".to_owned())
}

/// `<|startoftranscript|>`, then language and task on multilingual models, then
/// `<|notimestamps|>` unless decoding timestamps.
fn prompt(config: &Config, language: &str, task: Task, timestamps: bool) -> Vec<u32> {
    let t = &config.tokens;
    let mut prompt = vec![t.sot];
    if config.multilingual {
        prompt.push(config.languages[language]);
        prompt.push(match task {
            Task::Transcribe => t.transcribe,
            Task::Translate => t.translate,
        });
    }
    if !timestamps {
        prompt.push(t.no_timestamps);
    }
    prompt
}

impl StreamingTranscriber for Whisper {
    type Stream<'a> = Retranscribe<'a, Self>;

    /// An offline model's stream ([`Retranscribe`]): the audio after the last commit is
    /// transcribed again, with timestamps, once per [`StreamOptions::latency`] of new audio
    /// (default 1 s), and segments two passes agree on are committed. Whisper passes are long-form decoding with timestamps, so segments are
    /// Whisper's timestamped segments.
    fn stream(&mut self, options: &StreamOptions) -> Result<Retranscribe<'_, Self>, WhisperError> {
        Ok(Retranscribe::new(self, options))
    }
}
