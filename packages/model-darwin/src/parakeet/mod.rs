//! NVIDIA Parakeet TDT (v2 English, v3 25 European languages) on MLX, GPU only, from
//! packages exported by `transcribe-export parakeet` (`packages/model-mlx`); or on Core ML
//! from `transcribe-export parakeet --coreml` packages ([`coreml`]).
//!
//! The package's architecture is `parakeet-tdt`, its vocabulary `sentencepiece`, and it has
//! two graphs, both traced for each of [`Config::audio_buckets`]:
//!
//! - `encoder(audio [n], length [1])`: features, subsampling, conformer layers and the
//!   joint's encoder projection for audio padded to a bucket, masked to its valid length;
//! - `decoder(enc, enc_length, t, label, h, c, count, last_t)`: [`Config::decode_steps`]
//!   steps of greedy TDT decoding (NeMo's label looping) with the loop state on the device.
//!
//! Decoding is specified in `packages/model-darwin/docs/spec/parakeet-decoding.md`;
//! `transcribe_model_mlx.decode.parakeet` (Python) implements the same rules, and the tests
//! reproduce its transcripts token for token.

mod config;
pub mod coreml;
mod vocab;

use std::{
    collections::HashSet,
    path::Path,
    sync::Mutex,
    time::{Duration, Instant},
};

use transcribe_core::{
    Audio, AudioError, ModelInfo, Segment, Task, TranscribeOptions, Transcriber, Transcript,
};
use transcribe_mlx::{
    Array, Device, Dtype, Function, Stream, async_eval, eval, memory,
    runtime::{self, Confined},
};

use self::coreml::CoreMlModel;
pub use self::{
    config::{Config, Dims, GRAPH_VERSION},
    vocab::{Vocab, VocabError},
};
use crate::{
    ComputeUnits, DEFAULT_CACHE_LIMIT, Stats,
    package::{Package, PackageError, Runtime},
};

/// `architecture` of Parakeet TDT packages.
pub const ARCHITECTURE: &str = "parakeet-tdt";

/// Characters ending a sentence: a segment ends at a word ending with one of them.
const SENTENCE_END: [char; 3] = ['.', '!', '?'];

#[derive(Debug, thiserror::Error)]
pub enum ParakeetError {
    #[error(transparent)]
    Mlx(#[from] transcribe_mlx::Error),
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
    #[error("Parakeet transcribes only; translation is not supported")]
    TranslateUnsupported,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParakeetOptions {
    /// Compile the graphs (fused kernels).
    pub compile: bool,
    /// Run the traced audio lengths up to [`Config::warmup_samples`] (30 s) once while
    /// loading, so short transcriptions don't pay for kernel compilation; longer lengths
    /// compile on first use (10-35 ms).
    pub warmup: bool,
    /// Record peak memory per phase in [`Stats`] (benchmarks).
    pub track_memory: bool,
    /// Caps MLX's buffer cache, process-wide, when loading (decision `DARWIN-0002`).
    pub cache_limit: Option<usize>,
    /// Chunk length (samples) for long audio; at most, and by default, the largest traced
    /// length (MLX: 120 s; Core ML: 15 s).
    pub chunk_samples: Option<usize>,
    /// Core ML packages: run every model on these compute units instead of the ones the
    /// package records.
    pub compute_units: Option<ComputeUnits>,
}

impl Default for ParakeetOptions {
    fn default() -> Self {
        Self {
            compile: true,
            warmup: true,
            track_memory: false,
            cache_limit: Some(DEFAULT_CACHE_LIMIT),
            chunk_samples: None,
            compute_units: None,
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

/// What runs a [`Parakeet`]'s models.
enum Backend {
    /// Graphs living on the MLX thread.
    Mlx(Confined<Model>),
    /// Core ML models (`Send`, not `Sync`: the mutex is only ever taken through `&mut`).
    CoreMl(Box<Mutex<CoreMlModel>>),
}

impl Backend {
    fn chunk(&mut self, samples: &[f32]) -> Result<ChunkOutput, ParakeetError> {
        match self {
            Self::Mlx(model) => {
                let window = samples.to_vec();
                model.with(move |model| model.chunk(&window))
            }
            Self::CoreMl(model) => model
                .get_mut()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .chunk(samples),
        }
    }
}

/// A loaded Parakeet TDT model: MLX graphs on the MLX thread, or Core ML models; a
/// `Send + Sync` handle either way.
pub struct Parakeet {
    config: Config,
    info: ModelInfo,
    vocab: Vocab,
    punctuation: HashSet<String>,
    chunk_samples: usize,
    backend: Backend,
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
    /// Loads the package in `dir` (e.g. `models/parakeet-tdt-0.6b-v3-q8`).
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
        let backend = match package.runtime() {
            Runtime::Mlx => {
                if config.graph_version != GRAPH_VERSION {
                    return Err(ParakeetError::Unsupported(format!(
                        "graph version {} (this crate runs {GRAPH_VERSION}); re-export the model",
                        config.graph_version
                    )));
                }
                Backend::Mlx(Confined::try_new({
                    let config = config.clone();
                    move || Model::load(&package, config, options)
                })?)
            }
            Runtime::CoreMl => Backend::CoreMl(Box::new(Mutex::new(CoreMlModel::load(
                &package,
                config.clone(),
                &options,
            )?))),
        };
        Ok(Self {
            punctuation: config.punctuation.iter().cloned().collect(),
            chunk_samples: options.chunk_samples.unwrap_or(largest).clamp(1, largest),
            config,
            info,
            vocab,
            backend,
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

    /// Returns the buffers MLX keeps for reuse (process-wide) to the system; nothing for
    /// Core ML packages.
    pub fn release_memory(&self) -> Result<(), ParakeetError> {
        match self.backend {
            Backend::Mlx(_) => Ok(runtime::run(memory::clear_cache)?),
            Backend::CoreMl(_) => Ok(()),
        }
    }

    /// What runs the model.
    pub fn runtime(&self) -> Runtime {
        match self.backend {
            Backend::Mlx(_) => Runtime::Mlx,
            Backend::CoreMl(_) => Runtime::CoreMl,
        }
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
        for (index, chunk) in chunks(samples, self.chunk_samples, self.config.chunk_overlap)
            .into_iter()
            .enumerate()
        {
            let output = self.backend.chunk(&samples[chunk.start..chunk.end])?;
            self.stats.windows += 1;
            self.stats.encode += output.encode;
            self.stats.decode += output.decode;
            self.stats.encoder_peak_memory =
                self.stats.encoder_peak_memory.max(output.encoder_peak);
            self.stats.decoder_peak_memory =
                self.stats.decoder_peak_memory.max(output.decoder_peak);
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
            let times = self.token_times(&tokens);
            let mut first = 0;
            for k in 0..tokens.len() {
                let text = self.vocab.decode(&[tokens[k].id]);
                let ends_word = tokens
                    .get(k + 1)
                    .is_none_or(|next| self.vocab.starts_word(next.id));
                let sentence = text.ends_with(SENTENCE_END) && ends_word;
                if sentence || k + 1 == tokens.len() {
                    let ids: Vec<u32> = tokens[first..=k].iter().map(|t| t.id).collect();
                    let text = self.vocab.decode(&ids).trim().to_owned();
                    if !text.is_empty() {
                        segments.push(Segment {
                            start: Duration::from_secs_f64(times[first].0),
                            end: Duration::from_secs_f64(times[k].1),
                            text,
                            tokens: ids,
                        });
                    }
                    first = k + 1;
                }
            }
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
}

/// One encoded and decoded chunk: `(id, frame, duration)` tokens and timings.
struct ChunkOutput {
    tokens: Vec<(u32, u32, u32)>,
    encode: Duration,
    decode: Duration,
    encoder_peak: usize,
    decoder_peak: usize,
}

/// The MLX side of [`Parakeet`]; lives on the MLX thread.
struct Model {
    config: Config,
    dtype: Dtype,
    stream: Stream,
    track_memory: bool,
    encoder: Function,
    decoder: Function,
}

/// The decoder's loop state: frame, last label, LSTM `h` and `c`, emissions at the last
/// emission frame, and that frame.
type State = [Array; 6];

impl Model {
    fn load(
        package: &Package,
        config: Config,
        options: ParakeetOptions,
    ) -> Result<Self, ParakeetError> {
        runtime::check_export_streams()?;
        if let Some(limit) = options.cache_limit {
            memory::set_cache_limit(limit)?;
        }
        let dtype = Dtype::from_name(&config.dtype).ok_or_else(|| {
            ParakeetError::Unsupported(format!("compute dtype `{}`", config.dtype))
        })?;
        let mut graphs = package.load(Device::Gpu, options.compile)?;
        let model = Self {
            dtype,
            stream: Stream::new(Device::Gpu)?,
            track_memory: options.track_memory,
            encoder: graphs.take("encoder")?,
            decoder: graphs.take("decoder")?,
            config,
        };
        if options.warmup {
            let warmup = model.config.warmup_samples;
            for &bucket in model.config.audio_buckets.iter().filter(|&&b| b <= warmup) {
                let (enc, enc_length, _) = model.encode(&vec![0.0; bucket])?;
                let outputs = model.decoder.call(&model.decoder_args(
                    &enc,
                    &enc_length,
                    &model.initial_state()?,
                ))?;
                eval(&outputs.iter().collect::<Vec<_>>())?;
            }
        }
        Ok(model)
    }

    fn initial_state(&self) -> Result<State, ParakeetError> {
        let d = &self.config.dims;
        let shape = [d.pred_layers as i32, 1, d.pred_hidden as i32];
        let i32 = |v: i32| Array::from_slice(&[v], &[1]);
        Ok([
            i32(0)?,
            i32(self.config.blank as i32)?,
            Array::zeros(&shape, self.dtype, &self.stream)?,
            Array::zeros(&shape, self.dtype, &self.stream)?,
            i32(0)?,
            i32(-1)?,
        ])
    }

    fn decoder_args<'a>(
        &self,
        enc: &'a Array,
        enc_length: &'a Array,
        state: &'a State,
    ) -> Vec<&'a Array> {
        let mut args = vec![enc, enc_length];
        args.extend(state.iter());
        args
    }

    /// Encodes `samples` (at most the largest bucket), zero-padded to the shortest bucket
    /// that holds them; returns the encoder output, its valid length array and that length.
    fn encode(&self, samples: &[f32]) -> Result<(Array, Array, u32), ParakeetError> {
        let n = self
            .config
            .audio_buckets
            .iter()
            .copied()
            .find(|&b| b >= samples.len())
            .ok_or_else(|| {
                ParakeetError::Unsupported("chunk longer than the largest bucket".into())
            })?;
        let mut padded = vec![0f32; n];
        padded[..samples.len()].copy_from_slice(samples);
        let audio = Array::from_slice(&padded, &[n as i32])?;
        let length = Array::from_slice(&[samples.len() as i32], &[1])?;
        let mut out = self.encoder.call(&[&audio, &length])?.into_iter();
        let (Some(enc), Some(enc_length)) = (out.next(), out.next()) else {
            return Err(ParakeetError::Unsupported(
                "encoder must return enc, enc_length".into(),
            ));
        };
        eval(&[&enc, &enc_length])?;
        let frames = enc_length.item::<i32>()?.max(0) as u32;
        Ok((enc, enc_length, frames))
    }

    /// Encodes and decodes one chunk.
    fn chunk(&self, samples: &[f32]) -> Result<ChunkOutput, ParakeetError> {
        if self.track_memory {
            self.stream.synchronize()?;
            memory::reset_peak()?;
        }
        let start = Instant::now();
        let (enc, enc_length, frames) = self.encode(samples)?;
        let encode = start.elapsed();
        let encoder_peak = if self.track_memory {
            let peak = memory::peak()?;
            memory::reset_peak()?;
            peak
        } else {
            0
        };
        let start = Instant::now();
        let tokens = self.decode(&enc, &enc_length, frames)?;
        Ok(ChunkOutput {
            tokens,
            encode,
            decode: start.elapsed(),
            encoder_peak,
            decoder_peak: if self.track_memory {
                memory::peak()?
            } else {
                0
            },
        })
    }

    /// Greedy TDT decoding of one chunk: calls of `decode_steps` steps until the frame
    /// reaches `frames`. Each call is scheduled before the previous one's tokens are read,
    /// so the host and the device overlap; the loop state stays on the device.
    fn decode(
        &self,
        enc: &Array,
        enc_length: &Array,
        frames: u32,
    ) -> Result<Vec<(u32, u32, u32)>, ParakeetError> {
        let mut tokens = Vec::new();
        if frames == 0 {
            return Ok(tokens);
        }
        let call = |state: &State| -> Result<([Array; 3], State), ParakeetError> {
            let outputs = self
                .decoder
                .call(&self.decoder_args(enc, enc_length, state))?;
            let [labels, steps, durations, t, label, h, c, count, last_t] =
                <[Array; 9]>::try_from(outputs).map_err(|_| {
                    ParakeetError::Unsupported("decoder must return 9 arrays".into())
                })?;
            Ok(([labels, steps, durations], [t, label, h, c, count, last_t]))
        };
        let mut current = call(&self.initial_state()?)?;
        loop {
            let ahead = call(&current.1)?;
            async_eval(&ahead.0.iter().chain(ahead.1.iter()).collect::<Vec<_>>())?;
            let [labels, steps, durations] = &current.0;
            let (labels, steps, durations) = (
                labels.to_vec::<i32>()?,
                steps.to_vec::<i32>()?,
                durations.to_vec::<i32>()?,
            );
            for ((label, frame), duration) in labels.into_iter().zip(steps).zip(durations) {
                if label >= 0 {
                    tokens.push((label as u32, frame as u32, duration as u32));
                }
            }
            if current.1[0].item::<i32>()? >= frames as i32 {
                return Ok(tokens);
            }
            current = ahead;
        }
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
