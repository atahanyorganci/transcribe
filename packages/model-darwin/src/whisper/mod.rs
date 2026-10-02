//! OpenAI Whisper on MLX, from packages ([`crate::package`]) exported by
//! `transcribe-export whisper` (`packages/model-mlx`); or on Core ML from
//! `transcribe-export whisper --coreml` packages ([`coreml`]), with the same windowing and
//! segmentation.
//!
//! The package's architecture is `whisper`, its vocabulary `tiktoken`, and it has two graphs
//! per device:
//!
//! - `encoder(audio)`: 30 s of 16 kHz audio `[480000]` → cross-attention K/V of every decoder
//!   layer (the log-mel front end is part of the graph);
//! - `decoder(tokens, offset, self_k, self_v, cross_k, cross_v)`: one token with a
//!   preallocated self-attention KV cache → logits and the updated cache.
//!
//! - `sampler(logits, bias, timestamps, n, last, penultimate, last_timestamp)`: the next
//!   token under Whisper's suppression and timestamp rules, with the rules' state kept on the
//!   device.
//!
//! With [`TranscribeOptions::timestamps`] (the default), audio is decoded like
//! `whisper.transcribe` with greedy decoding: segments come from timestamp tokens, each
//! window starts where the last complete segment ended, and likely-silent windows are
//! skipped (see [`segments`]). Without, audio is split into fixed 30 s windows decoded like
//! `whisper.decode` without timestamps, one segment each. On a multilingual model the
//! language is detected from the first window unless given.
//!
//! `transcribe_model_mlx.decode.whisper` (Python) implements the same decoding; the tests
//! reproduce its transcripts token for token.
//!
//! [`Whisper`] is a `Send + Sync` handle: the graphs live on the MLX thread
//! ([`transcribe_mlx::runtime`]) and each window is processed there.

mod config;
pub mod coreml;
pub mod segments;
mod vocab;

use std::{
    path::Path,
    sync::Mutex,
    time::{Duration, Instant},
};

use transcribe_core::{
    Audio, AudioError, ModelInfo, Segment, Task, TranscribeOptions, Transcriber, Transcript,
};
use transcribe_mlx::{
    Array, Device, Dtype, Function, Stream, async_eval, eval, memory, ops,
    runtime::{self, Confined},
};

use self::coreml::CoreMlModel;
pub use self::{
    config::{Config, Dims, GRAPH_VERSION, SpecialTokens},
    vocab::{Vocab, VocabError},
};
use crate::{
    ComputeUnits, DEFAULT_CACHE_LIMIT, Stats,
    package::{Package, PackageError, Runtime},
};

/// `architecture` of Whisper packages.
pub const ARCHITECTURE: &str = "whisper";

#[derive(Debug, thiserror::Error)]
pub enum WhisperError {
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
    #[error("translation is not supported by English-only models")]
    TranslateUnsupported,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WhisperOptions {
    /// Device to run on; the package must have its graphs ([`Package::devices`]).
    pub device: Device,
    /// Compile the graphs (fused kernels; the first call traces and compiles them). GPU
    /// only: MLX compiles fused CPU kernels by invoking a C++ compiler at run time, which
    /// end-user machines may not have (and it was not faster in benchmarks).
    pub compile: bool,
    /// Run the graphs once while loading, so the first transcription does not pay for
    /// kernel compilation.
    pub warmup: bool,
    /// Record MLX's peak memory while encoding and while decoding ([`Stats`]). Resets MLX's
    /// process-wide peak counter around each phase; for benchmarks.
    pub track_memory: bool,
    /// Encode windows shorter than 30 s at the shortest length the package has that holds
    /// them (10 or 20 s, [`Config::audio_buckets`]) instead of padding them to 30 s, as
    /// whisper.cpp's `audio_ctx` does: up to 3× less encoder time for short audio. Core ML
    /// packages have the short lengths only for large-v3 and large-v3-turbo, whose word
    /// error rate doesn't rise; smaller models decode short windows again and again
    /// (decision `REC-0016`, `docs/decisions/REC-0016-short-window-models.md` at the
    /// repository root).
    pub short_windows: bool,
    /// Caps MLX's buffer cache (process-wide, set when loading). MLX keeps freed buffers for
    /// reuse, by default up to its memory limit: 0.6–1.2 GiB after a large-v3 window. 128 MiB
    /// keeps decoding as fast and returns the rest; `None` leaves MLX's setting alone.
    pub cache_limit: Option<usize>,
    /// Core ML packages: run every model on these compute units instead of the ones the
    /// package records. (`device`, `compile`, `track_memory` and `cache_limit` are MLX's.)
    pub compute_units: Option<ComputeUnits>,
}

impl Default for WhisperOptions {
    fn default() -> Self {
        Self {
            device: Device::Gpu,
            compile: true,
            warmup: true,
            track_memory: false,
            short_windows: true,
            cache_limit: Some(DEFAULT_CACHE_LIMIT),
            compute_units: None,
        }
    }
}

/// What runs a [`Whisper`]'s models.
enum Backend {
    /// Graphs living on the MLX thread.
    Mlx(Confined<Model>),
    /// Core ML models (`Send`, not `Sync`: the mutex is only ever taken through `&mut`).
    CoreMl(Box<Mutex<CoreMlModel>>),
}

/// A loaded Whisper model: MLX graphs on the MLX thread, or Core ML models; a
/// `Send + Sync` handle either way.
pub struct Whisper {
    config: Config,
    info: ModelInfo,
    vocab: Vocab,
    backend: Backend,
    stats: Stats,
}

/// One decoded window and its timings.
struct WindowOutput {
    encoder_peak_memory: usize,
    decoder_peak_memory: usize,
    language: String,
    /// Sampled tokens, without the prompt and end-of-text.
    tokens: Vec<u32>,
    /// Sum of the sampled tokens' log-probabilities, end-of-text included.
    sum_logprob: f32,
    /// Probability of `<|nospeech|>` after `<|startoftranscript|>`.
    no_speech_prob: f32,
    encode: Duration,
    decode: Duration,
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

/// One window to decode, as sent to the MLX thread.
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
        let backend = match package.runtime() {
            Runtime::Mlx => Backend::Mlx(Confined::try_new({
                let config = config.clone();
                move || Model::load(&package, config, options)
            })?),
            Runtime::CoreMl => Backend::CoreMl(Box::new(Mutex::new(CoreMlModel::load(
                &package,
                config.clone(),
                &options,
            )?))),
        };
        Ok(Self {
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

    /// Returns the buffers MLX keeps for reuse (process-wide) to the system, e.g. when the
    /// app goes idle. The model's weights stay loaded.
    pub fn release_memory(&self) -> Result<(), WhisperError> {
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
}

impl Whisper {
    /// Decodes one window (on the MLX thread, or with Core ML) and adds its timings to
    /// [`Whisper::stats`].
    fn window(&mut self, request: WindowRequest) -> Result<WindowOutput, WhisperError> {
        let output = match &mut self.backend {
            Backend::Mlx(model) => model.with(move |model| model.window(request))?,
            Backend::CoreMl(model) => model
                .get_mut()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .window(request)?,
        };
        self.stats.windows += 1;
        self.stats.encode += output.encode;
        self.stats.decode += output.decode;
        self.stats.tokens += output.tokens.len();
        self.stats.encoder_peak_memory = self
            .stats
            .encoder_peak_memory
            .max(output.encoder_peak_memory);
        self.stats.decoder_peak_memory = self
            .stats
            .decoder_peak_memory
            .max(output.decoder_peak_memory);
        Ok(output)
    }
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

/// Cross-attention keys and values of every decoder layer, `[n_text_layer, 1, n_audio_ctx,
/// n_text_state]` each.
type Cross = (Array, Array);

/// Self-attention caches, `(k_0, v_0, k_1, v_1, …)`, `[1, n_text_ctx, n_text_state]` each.
type Cache = Vec<Array>;

/// The MLX side of [`Whisper`]; lives on the MLX thread.
struct Model {
    config: Config,
    track_memory: bool,
    /// Encoder input lengths to pad windows to, ascending ([`WhisperOptions::short_windows`]).
    buckets: Vec<usize>,
    /// dtype of the self-attention cache ([`Config::dtype`]).
    dtype: Dtype,
    stream: Stream,
    encoder: Function,
    decoder: Function,
    sampler: Function,
    /// `[n_vocab]` logit bias: `-inf` for suppressed tokens, 0 elsewhere.
    suppress: Array,
    /// `suppress` plus the blank/EOT suppression of the first sampled token.
    suppress_first: Array,
}

impl Model {
    fn load(
        package: &Package,
        config: Config,
        options: WhisperOptions,
    ) -> Result<Self, WhisperError> {
        runtime::check_export_streams()?;
        if let Some(limit) = options.cache_limit {
            memory::set_cache_limit(limit)?;
        }
        if config.graph_version != GRAPH_VERSION {
            return Err(WhisperError::Unsupported(format!(
                "graph version {} (this crate runs {GRAPH_VERSION}); re-export the model",
                config.graph_version
            )));
        }
        let compile = options.compile && options.device == Device::Gpu;
        let dtype = Dtype::from_name(&config.dtype).ok_or_else(|| {
            WhisperError::Unsupported(format!("compute dtype `{}`", config.dtype))
        })?;
        let mut graphs = package.load(options.device, compile)?;
        let n_vocab = config.dims.n_vocab;
        let bias = |tokens: &[&[u32]]| -> Result<Array, WhisperError> {
            let mut values = vec![0f32; n_vocab];
            for &token in tokens.iter().copied().flatten() {
                values[token as usize] = f32::NEG_INFINITY;
            }
            Ok(Array::from_slice(&values, &[n_vocab as i32])?)
        };
        let buckets = if options.short_windows && !config.audio_buckets.is_empty() {
            config.audio_buckets.clone()
        } else {
            vec![config.chunk_samples]
        };
        let model = Self {
            buckets,
            track_memory: options.track_memory,
            dtype,
            stream: Stream::new(options.device)?,
            encoder: graphs.take("encoder")?,
            decoder: graphs.take("decoder")?,
            sampler: graphs.take("sampler")?,
            suppress: bias(&[&config.suppress_tokens])?,
            suppress_first: bias(&[&config.suppress_tokens, &config.suppress_blank])?,
            config,
        };
        if options.warmup {
            // Every encoder length and both decoder traces (one token, a prompt) for each, so
            // nothing compiles mid-transcription.
            for &bucket in &model.buckets {
                let cross = model.encode(&vec![0.0; bucket])?;
                let sot = model.config.tokens.sot;
                let (logits, cache) = model.run(&[sot], 0, model.empty_cache()?, &cross)?;
                let (prompt, _) = model.run(&[sot, sot], 1, cache, &cross)?;
                eval(&[&logits, &prompt])?;
            }
        }
        Ok(model)
    }

    /// Encodes and decodes one window; detects the language first if none is given.
    fn window(&self, request: WindowRequest) -> Result<WindowOutput, WhisperError> {
        if self.track_memory {
            // Work from the previous window (the step decoded ahead of end-of-text) may still
            // hold buffers; let it finish so they don't count towards this window.
            self.stream.synchronize()?;
            memory::reset_peak()?;
        }
        let start = Instant::now();
        let cross = self.encode(&request.samples)?;
        eval(&[&cross.0, &cross.1])?;
        let encode = start.elapsed();
        let encoder_peak_memory = if self.track_memory {
            let peak = memory::peak()?;
            memory::reset_peak()?;
            peak
        } else {
            0
        };
        let start = Instant::now();
        let mut output = self.decode(
            &cross,
            request.language,
            request.task,
            request.max_tokens,
            request.timestamps,
        )?;
        output.encode = encode;
        output.decode = start.elapsed();
        output.encoder_peak_memory = encoder_peak_memory;
        if self.track_memory {
            output.decoder_peak_memory = memory::peak()?;
        }
        Ok(output)
    }

    fn empty_cache(&self) -> Result<Cache, WhisperError> {
        let d = &self.config.dims;
        let shape = [1, d.n_text_ctx as i32, d.n_text_state as i32];
        (0..2 * d.n_text_layer)
            .map(|_| Ok(Array::zeros(&shape, self.dtype, &self.stream)?))
            .collect()
    }

    /// Encodes one window, zero-padded to the shortest encoder length that holds it (30 s
    /// unless [`WhisperOptions::short_windows`]).
    fn encode(&self, window: &[f32]) -> Result<Cross, WhisperError> {
        let n = self
            .buckets
            .iter()
            .copied()
            .find(|&n| n >= window.len())
            .unwrap_or(self.config.chunk_samples);
        let audio = if window.len() == n {
            Array::from_slice(window, &[n as i32])?
        } else {
            let mut padded = vec![0f32; n];
            padded[..window.len()].copy_from_slice(window);
            Array::from_slice(&padded, &[n as i32])?
        };
        let mut out = self.encoder.call(&[&audio])?.into_iter();
        match (out.next(), out.next()) {
            (Some(k), Some(v)) => Ok((k, v)),
            _ => Err(WhisperError::Unsupported(
                "encoder must return cross_k, cross_v".into(),
            )),
        }
    }

    /// Runs the decoder on `tokens` (`[1, T]` int32) at `offset`; returns logits
    /// `[1, T, n_vocab]` and the updated caches. `cache` is consumed, so MLX can update it
    /// in place once nothing else refers to it.
    fn call_decoder(
        &self,
        tokens: &Array,
        offset: usize,
        cache: Cache,
        cross: &Cross,
    ) -> Result<(Array, Cache), WhisperError> {
        let offset = Array::from_slice(&[offset as i32], &[1])?;
        let mut args = vec![tokens, &offset, &cross.0, &cross.1];
        args.extend(cache.iter());
        let outputs = self.decoder.call(&args)?;
        drop(cache);
        let mut outputs = outputs.into_iter();
        let logits = outputs.next().ok_or_else(|| {
            WhisperError::Unsupported("decoder must return logits and caches".into())
        })?;
        let cache: Cache = outputs.collect();
        if cache.len() != 2 * self.config.dims.n_text_layer {
            return Err(WhisperError::Unsupported(format!(
                "decoder returned {} caches, expected {}",
                cache.len(),
                2 * self.config.dims.n_text_layer
            )));
        }
        Ok((logits, cache))
    }

    /// Decodes `tokens` (one, or a prompt padded to [`Config::prompt_tokens`]) at `offset`.
    fn run(
        &self,
        tokens: &[u32],
        offset: usize,
        cache: Cache,
        cross: &Cross,
    ) -> Result<(Array, Cache), WhisperError> {
        let n = if tokens.len() == 1 {
            1
        } else {
            self.config.prompt_tokens
        };
        let mut padded: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        padded.resize(n, *padded.last().expect("non-empty tokens"));
        let tokens = Array::from_slice(&padded, &[1, n as i32])?;
        self.call_decoder(&tokens, offset, cache, cross)
    }

    /// Row `index` of logits `[1, T, n_vocab]`, as `[1, 1, n_vocab]`.
    fn row(&self, logits: &Array, index: usize) -> Result<Array, WhisperError> {
        let n_vocab = self.config.dims.n_vocab as i32;
        let index = index as i32;
        Ok(ops::slice(
            logits,
            &[0, index, 0],
            &[1, index + 1, n_vocab],
            &self.stream,
        )?)
    }

    /// Most likely language after `<|startoftranscript|>` (`logits` of that position).
    fn best_language(&self, logits: &Array) -> Result<String, WhisperError> {
        Ok(best_language(&self.config, &logits.to_vec::<f32>()?))
    }

    fn prompt(&self, language: &str, task: Task, timestamps: bool) -> Vec<u32> {
        prompt(&self.config, language, task, timestamps)
    }

    /// Prompts and decodes one window greedily through the `sampler` graph (Whisper's
    /// suppression rules, and its timestamp rules if `timestamps`). The prompt is decoded in
    /// one call; without a `language`, the `<|startoftranscript|>` logits pick it first (two
    /// calls). Each step's graph is scheduled before the previous token is read back, so the
    /// host and the device overlap; the rules' state stays on the device.
    fn decode(
        &self,
        cross: &Cross,
        language: Option<String>,
        task: Task,
        max_tokens: usize,
        timestamps: bool,
    ) -> Result<WindowOutput, WhisperError> {
        let tokens_config = &self.config.tokens;
        let sot = tokens_config.sot;
        let cache = self.empty_cache()?;
        let (language, prompt, first, mut logits, mut cache) = match language {
            None if self.config.multilingual => {
                let (logits, cache) = self.run(&[sot], 0, cache, cross)?;
                let first = self.row(&logits, 0)?;
                let language = self.best_language(&first)?;
                let prompt = self.prompt(&language, task, timestamps);
                let (logits, cache) = self.run(&prompt[1..], 1, cache, cross)?;
                let last = self.row(&logits, prompt.len() - 2)?;
                (language, prompt, first, last, cache)
            }
            language => {
                let language = language.unwrap_or_else(|| "en".to_owned());
                let prompt = self.prompt(&language, task, timestamps);
                let (logits, cache) = self.run(&prompt, 0, cache, cross)?;
                let first = self.row(&logits, 0)?;
                let last = self.row(&logits, prompt.len() - 1)?;
                (language, prompt, first, last, cache)
            }
        };
        let probs = ops::softmax(&first, -1, &self.stream)?.to_vec::<f32>()?;
        let no_speech_prob = probs[tokens_config.no_speech as usize];
        let mut offset = prompt.len();
        let max_tokens = max_tokens.min(self.config.dims.n_text_ctx.saturating_sub(offset));
        let flag = Array::from_slice(&[timestamps], &[1])?;
        let state = |value: i32| Array::from_slice(&[value], &[1]);
        // Tokens sampled, last, penultimate, last timestamp.
        let mut state = [state(0)?, state(-1)?, state(-1)?, state(-1)?];
        let mut output = WindowOutput {
            encoder_peak_memory: 0,
            decoder_peak_memory: 0,
            language,
            tokens: Vec::new(),
            sum_logprob: 0.0,
            no_speech_prob,
            encode: Duration::ZERO,
            decode: Duration::ZERO,
        };
        while output.tokens.len() < max_tokens {
            let bias = if output.tokens.is_empty() {
                &self.suppress_first
            } else {
                &self.suppress
            };
            let [s0, s1, s2, s3] = &state;
            let sampled = self.sampler.call(&[&logits, bias, &flag, s0, s1, s2, s3])?;
            let [next, logprob, n, last, penultimate, last_timestamp] =
                <[Array; 6]>::try_from(sampled).map_err(|_| {
                    WhisperError::Unsupported("sampler must return 6 arrays".into())
                })?;
            let ahead = if output.tokens.len() + 1 < max_tokens {
                let step = self.call_decoder(&next, offset, cache, cross)?;
                async_eval(&[&step.0, &logprob, &n, &last, &penultimate, &last_timestamp])?;
                Some(step)
            } else {
                None
            };
            let id = next.item::<i32>()? as u32;
            output.sum_logprob += logprob.item::<f32>()?;
            if id == tokens_config.eot {
                break;
            }
            output.tokens.push(id);
            offset += 1;
            state = [n, last, penultimate, last_timestamp];
            match ahead {
                Some((l, c)) => (logits, cache) = (l, c),
                None => break,
            }
        }
        Ok(output)
    }
}
