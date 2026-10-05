//! NVIDIA Parakeet TDT (v2 English, v3 25 European languages) on Core ML, from packages
//! exported by `transcribe-export parakeet` (`packages/models`).
//!
//! The package's architecture is `parakeet-tdt`, its vocabulary `sentencepiece`, and its
//! Core ML models a front end and an encoder (one function per audio length,
//! [`Config::audio_buckets`]) and a decoder that runs one greedy step per call; the host
//! runs NeMo's greedy TDT loop (label looping).
//!
//! Decoding is specified in `packages/model-darwin/docs/spec/parakeet-decoding.md`;
//! `transcribe_models.parakeet.Parakeet` (Python) implements the same rules, and the tests
//! reproduce its transcripts token for token.

mod config;
mod model;
mod vocab;

use std::{collections::HashSet, path::Path, sync::Mutex, time::Duration};

use transcribe_core::{
    Audio, AudioError, ModelInfo, Retranscribe, Segment, StreamOptions, StreamingTranscriber, Task,
    TranscribeOptions, Transcriber, Transcript,
};

use self::model::Model;
pub use self::{
    config::{Config, Dims},
    model::{COREML_VERSION, COREML_VERSIONS},
    vocab::{Vocab, VocabError},
};
use crate::{
    ComputeUnits, Stats,
    common::Boost,
    package::{Package, PackageError},
    transducer,
};

/// `architecture` of Parakeet TDT packages.
pub const ARCHITECTURE: &str = "parakeet-tdt";

#[derive(Debug, thiserror::Error)]
pub enum ParakeetError {
    #[error(transparent)]
    CoreMl(#[from] transcribe_coreml::Error),
    #[error(transparent)]
    Audio(#[from] AudioError),
    #[error(transparent)]
    Package(#[from] PackageError),
    #[error(transparent)]
    Decoder(#[from] crate::NativeDecoderError),
    #[error("parsing the vocabulary: {0}")]
    Vocab(#[from] VocabError),
    #[error("unsupported model: {0}")]
    Unsupported(String),
    #[error("language `{0}` is not supported by this model")]
    UnsupportedLanguage(String),
    #[error("Parakeet transcribes only; translation is not supported")]
    TranslateUnsupported,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParakeetOptions {
    /// Run every model once while loading (every audio length), so the first transcription
    /// doesn't pay for setting them up on their devices.
    pub warmup: bool,
    /// Chunk length (samples) for long audio; at most, and by default, the largest audio
    /// length of the package (30 s).
    pub chunk_samples: Option<usize>,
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

impl Default for ParakeetOptions {
    fn default() -> Self {
        Self {
            warmup: true,
            chunk_samples: None,
            compute_units: None,
            boost: true,
            loaded_lengths: 1,
        }
    }
}

/// A decoded token: id, encoder frame and duration (frames) within its chunk, and the
/// chunk's index and first sample.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Token {
    pub id: u32,
    pub frame: u32,
    pub duration: u32,
    pub chunk: usize,
    pub offset: usize,
}

/// One chunk of the audio: its samples, and the samples whose words it keeps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Chunk {
    pub start: usize,
    pub end: usize,
    pub keep_from: usize,
    pub keep_to: usize,
}

/// Window (samples) of the energy that picks chunk starts ([`quietest`]).
const QUIET_WINDOW: usize = 400;
/// Step (samples) between the windows [`quietest`] compares.
const QUIET_HOP: usize = 160;

/// Center of the 400-sample (25 ms) window of `samples` with the least energy among those
/// starting at `lo`, `lo + 160`, … below `hi` (the first on ties). Energies are
/// differences of `f64` prefix sums, like the Python decoder's, so both pick the same one.
pub fn quietest(samples: &[f32], lo: usize, hi: usize) -> usize {
    let hi = hi.min((samples.len() + 1).saturating_sub(QUIET_WINDOW));
    if hi <= lo {
        return lo;
    }
    let mut prefix = Vec::with_capacity(hi - lo + QUIET_WINDOW);
    let mut sum = 0f64;
    prefix.push(sum);
    for &x in &samples[lo..hi - 1 + QUIET_WINDOW] {
        let x = f64::from(x);
        sum += x * x;
        prefix.push(sum);
    }
    let mut best = (f64::INFINITY, 0);
    for start in (0..hi - lo).step_by(QUIET_HOP) {
        let energy = prefix[start + QUIET_WINDOW] - prefix[start];
        if energy < best.0 {
            best = (energy, start);
        }
    }
    lo + best.1 + QUIET_WINDOW / 2
}

/// Chunks of `samples`: windows of at most `size` samples; audio of at most `size` samples
/// is one chunk. Cuts fall at quiet points ([`quietest`]), because Parakeet transcribes a
/// window that starts or ends inside a word badly: a chunk starting mid-word can decode to
/// nothing, and one ending mid-word can switch language (NeMo does both). A chunk that
/// doesn't reach the end of the audio ends at the quietest point of its last `overlap / 2`
/// samples; the next one is planned to start `size - overlap` after it (`overlap` at most a
/// quarter of `size`) and starts at the quietest point of the half-overlap before that. Each
/// chunk keeps the words that start in its keep range, cut in the middle of the overlaps.
pub fn chunks(samples: &[f32], size: usize, overlap: usize) -> Vec<Chunk> {
    let n = samples.len();
    if n <= size {
        return vec![Chunk {
            start: 0,
            end: n,
            keep_from: 0,
            keep_to: n,
        }];
    }
    let overlap = overlap.min(size / 4);
    let half = QUIET_WINDOW / 2;
    let mut bounds = Vec::new();
    let mut start = 0;
    while start + size < n {
        // Window centers in [start + size - overlap / 2, start + size].
        let end = quietest(
            samples,
            (start + size).saturating_sub(overlap / 2 + half),
            start + size - half + 1,
        );
        let planned = start + size - overlap;
        let following =
            quietest(samples, planned.saturating_sub(overlap / 2), planned).min(end - 1);
        bounds.push((start, end));
        start = following;
    }
    bounds.push((start, n));
    let mut out: Vec<Chunk> = Vec::with_capacity(bounds.len());
    for (k, &(start, end)) in bounds.iter().enumerate() {
        out.push(Chunk {
            start,
            end,
            keep_from: out.last().map_or(0, |previous| previous.keep_to),
            keep_to: bounds.get(k + 1).map_or(n, |&(next, _)| (next + end) / 2),
        });
    }
    out
}

/// A loaded Parakeet TDT model; a `Send + Sync` handle to its Core ML models.
pub struct Parakeet {
    config: Config,
    info: ModelInfo,
    vocab: Vocab,
    punctuation: HashSet<String>,
    chunk_samples: usize,
    boost: bool,
    /// `Model` is `Send`, not `Sync`: the mutex is only ever taken through `&mut`.
    model: Mutex<Model>,
    stats: Stats,
}

impl std::fmt::Debug for Parakeet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Parakeet")
            .field("info", &self.info)
            .finish_non_exhaustive()
    }
}

impl Parakeet {
    /// Loads the package in `dir` (e.g. `models/parakeet-tdt-0.6b-v3`).
    pub fn load(dir: impl AsRef<Path>, options: ParakeetOptions) -> Result<Self, ParakeetError> {
        Self::from_package(Package::open(dir)?, options)
    }

    pub fn from_package(package: Package, options: ParakeetOptions) -> Result<Self, ParakeetError> {
        let manifest = package.manifest();
        if manifest.architecture != ARCHITECTURE {
            return Err(ParakeetError::Unsupported(format!(
                "architecture `{}` (expected `{ARCHITECTURE}`)",
                manifest.architecture
            )));
        }
        let config: Config = package.config()?;
        let largest = *config
            .audio_buckets
            .last()
            .ok_or_else(|| ParakeetError::Unsupported("no audio buckets".into()))?;
        let vocab = Vocab::parse(&String::from_utf8_lossy(
            &package.vocabulary("sentencepiece")?,
        ))?;
        let info = ModelInfo {
            name: manifest.name.clone(),
            sample_rate: config.sample_rate,
            languages: config.languages.clone(),
            translate: false,
        };
        let model = Model::load(&package, config.clone(), &options)?;
        Ok(Self {
            punctuation: config.punctuation.iter().cloned().collect(),
            chunk_samples: options.chunk_samples.unwrap_or(largest).clamp(1, largest),
            boost: options.boost,
            config,
            info,
            vocab,
            model: Mutex::new(model),
            stats: Stats::default(),
        })
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    fn model(&mut self) -> &mut Model {
        self.model
            .get_mut()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn vocab(&self) -> &Vocab {
        &self.vocab
    }

    /// Timings of the last transcription.
    pub fn stats(&self) -> Stats {
        self.stats
    }

    /// Every token of `samples`, chunk by chunk, merged by whole words: each chunk keeps the
    /// words whose first token starts in its keep range.
    pub fn tokens(&mut self, samples: &[f32]) -> Result<Vec<Token>, ParakeetError> {
        self.stats = Stats::default();
        if samples.len() / self.config.hop_length < 2 {
            return Ok(Vec::new()); // fewer than two feature frames: nothing to normalize
        }
        let frame_samples = self.config.frame_samples();
        let mut merged = Vec::new();
        let all = chunks(samples, self.chunk_samples, self.config.chunk_overlap);
        let first = all.first().map_or(0, |c| c.end - c.start);
        let delay = self.model().boost_delay(first);
        let _boost = Boost::start(self.boost, delay);
        for (index, chunk) in all.into_iter().enumerate() {
            let output = self.model().chunk(&samples[chunk.start..chunk.end])?;
            self.stats.add(&output.stats);
            let tokens: Vec<Token> = output
                .tokens
                .into_iter()
                .map(|(id, frame, duration)| Token {
                    id,
                    frame,
                    duration,
                    chunk: index,
                    offset: chunk.start,
                })
                .collect();
            for word in self.words(&tokens) {
                let at = chunk.start + word[0].frame as usize * frame_samples;
                if (chunk.keep_from..chunk.keep_to).contains(&at) {
                    merged.extend_from_slice(word);
                }
            }
        }
        self.stats.tokens = merged.len();
        Ok(merged)
    }

    /// `tokens` grouped into words: a word starts at a piece beginning with `▁` (or at the
    /// first token) and takes the pieces that follow, punctuation included.
    pub fn words<'a>(&self, tokens: &'a [Token]) -> Vec<&'a [Token]> {
        let mut words = Vec::new();
        let mut start = 0;
        for (k, token) in tokens.iter().enumerate() {
            if k > start && self.vocab.starts_word(token.id) {
                words.push(&tokens[start..k]);
                start = k;
            }
        }
        if start < tokens.len() {
            words.push(&tokens[start..]);
        }
        words
    }

    /// Start and end (s) of each token: its frame and frame + duration; a punctuation token
    /// starts and ends where the previous token ends (NeMo `_refine_timestamps_tdt`).
    pub fn token_times(&self, tokens: &[Token]) -> Vec<(f64, f64)> {
        let rate = f64::from(self.config.sample_rate);
        let frame = self.config.frame_samples() as f64 / rate;
        let mut times: Vec<(f64, f64)> = Vec::with_capacity(tokens.len());
        for (k, token) in tokens.iter().enumerate() {
            let start = token.offset as f64 / rate + f64::from(token.frame) * frame;
            let end = start + f64::from(token.duration) * frame;
            let punctuation = self.punctuation.contains(&self.vocab.decode(&[token.id]));
            times.push(match times.last() {
                Some(&(_, previous)) if k > 0 && punctuation => (previous, previous),
                _ => (start, end),
            });
        }
        times
    }
}

impl Transcriber for Parakeet {
    type Error = ParakeetError;

    fn info(&self) -> &ModelInfo {
        &self.info
    }

    /// See the module documentation. `language` only selects what [`Transcript::language`]
    /// reports: the model detects the language itself. `max_tokens_per_segment` doesn't
    /// apply (a transducer emits at most `max_symbols` tokens per frame).
    fn transcribe(
        &mut self,
        audio: Audio<'_>,
        options: &TranscribeOptions,
    ) -> Result<Transcript, ParakeetError> {
        audio.require_sample_rate(self.config.sample_rate)?;
        if options.task == Task::Translate {
            return Err(ParakeetError::TranslateUnsupported);
        }
        let language = match &options.language {
            Some(code) if self.info.languages.contains(code) => Some(code.clone()),
            Some(code) => return Err(ParakeetError::UnsupportedLanguage(code.clone())),
            None if self.info.languages.len() == 1 => Some(self.info.languages[0].clone()),
            None => None,
        };
        let samples = audio.samples();
        let tokens = self.tokens(samples)?;
        let rate = f64::from(self.config.sample_rate);
        let mut segments = Vec::new();
        if options.timestamps {
            let ids: Vec<u32> = tokens.iter().map(|t| t.id).collect();
            segments = transducer::sentences(&self.vocab, &ids, &self.token_times(&tokens));
        } else {
            let all = chunks(samples, self.chunk_samples, self.config.chunk_overlap);
            for (index, chunk) in all.iter().enumerate() {
                let ids: Vec<u32> = tokens
                    .iter()
                    .filter(|t| t.chunk == index)
                    .map(|t| t.id)
                    .collect();
                let text = self.vocab.decode(&ids).trim().to_owned();
                if !text.is_empty() {
                    segments.push(Segment {
                        start: Duration::from_secs_f64(chunk.keep_from as f64 / rate),
                        end: Duration::from_secs_f64(
                            chunk.keep_to.min(samples.len()) as f64 / rate,
                        ),
                        text,
                        tokens: ids,
                    });
                }
            }
        }
        Ok(Transcript::from_segments(segments, language))
    }

    /// Runs the front end and encoder that a transcription of `duration` would start with
    /// on silence, and one decoder step (Neural Engine functions slow down within seconds
    /// of idling, each on its own; decision `REC-0027`).
    fn prepare(&mut self, duration: Duration) -> Result<(), ParakeetError> {
        let samples = (duration.as_secs_f64() * f64::from(self.config.sample_rate)) as usize;
        let samples = samples.min(self.chunk_samples);
        self.model().prepare(samples)
    }
}

/// One encoded and decoded chunk: `(id, frame, duration)` tokens and timings.
struct ChunkOutput {
    tokens: Vec<(u32, u32, u32)>,
    stats: Stats,
}

impl StreamingTranscriber for Parakeet {
    type Stream<'a> = Retranscribe<'a, Self>;

    /// An offline model's stream ([`Retranscribe`]): the audio after the last commit is
    /// transcribed again, with timestamps, once per [`StreamOptions::latency`] of new audio
    /// (default 1 s), and segments two passes agree on are committed. Passes are sentence segments.
    fn stream(&mut self, options: &StreamOptions) -> Result<Retranscribe<'_, Self>, ParakeetError> {
        Ok(Retranscribe::new(self, options))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunks_cover_the_audio_and_cut_in_the_overlaps() {
        assert_eq!(
            chunks(&[0.0; 100], 120, 15),
            [Chunk {
                start: 0,
                end: 100,
                keep_from: 0,
                keep_to: 100
            }]
        );
        // 62 s of constant signal in 30 s chunks: overlap 7.5 s (a quarter), so chunks are
        // planned 22.5 s apart; with no quieter point, each starts at the first window of
        // the half-overlap before that (3.75 s earlier). The Python decoder's tests check the
        // same cases.
        let rate = 16_000;
        let loud = vec![0.5f32; 988_000];
        let all = chunks(&loud, 30 * rate, 15 * rate);
        let starts: Vec<usize> = all.iter().map(|c| c.start).collect();
        assert_eq!(starts, [0, 300_200, 600_400]);
        // With no quieter point, chunks end half an overlap (3.75 s) before their maximum.
        let ends: Vec<usize> = all.iter().map(|c| c.end).collect();
        assert_eq!(ends, [420_000, 720_200, 988_000]);
        assert_eq!(all[0].keep_from, 0);
        for pair in all.windows(2) {
            assert_eq!(pair[0].keep_to, pair[1].keep_from);
            assert_eq!(pair[0].keep_to, (pair[1].start + pair[0].end) / 2);
        }
        assert_eq!(all[2].keep_to, 988_000);
        for c in &all {
            assert!(c.start <= c.keep_from && c.keep_to <= c.end && c.end - c.start <= 30 * rate);
        }
        // Silent stretches in the search ranges are where chunks start and end.
        let mut speech = loud.clone();
        speech[340_000..341_000].fill(0.0);
        speech[430_000..431_000].fill(0.0);
        let all = chunks(&speech, 30 * rate, 15 * rate);
        assert!((340_000..341_000).contains(&all[1].start), "{:?}", all[1]);
        assert_eq!(all[0].end, 430_240);
    }

    #[test]
    fn quietest_picks_the_lowest_energy_window() {
        let mut x = vec![1f32; 4_000];
        x[2_000..2_500].fill(0.1);
        // The first window entirely inside the quiet stretch starts at 2,080.
        assert_eq!(quietest(&x, 0, 3_000), 2_080 + 200);
        assert_eq!(quietest(&x, 0, 100), 200); // one window
        assert_eq!(quietest(&x, 50, 10), 50); // empty range
        assert_eq!(quietest(&x[..300], 0, 100), 0); // shorter than a window
    }
}
