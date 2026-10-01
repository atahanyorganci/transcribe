//! OpenAI Whisper on MLX, from packages ([`crate::package`]) exported by
//! `transcribe-export whisper` (`packages/model-mlx`).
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
pub mod segments;
mod vocab;

use std::{
    path::Path,
    time::{Duration, Instant},
};

use transcribe_core::{
    Audio, AudioError, ModelInfo, Segment, Task, TranscribeOptions, Transcriber, Transcript,
};
use transcribe_mlx::{
    Array, Device, Dtype, Function, Stream, async_eval, eval, memory, ops,
    runtime::{self, Confined},
};

pub use self::{
    config::{Config, Dims, SpecialTokens},
    vocab::{Vocab, VocabError},
};
use crate::package::{Package, PackageError};

/// `architecture` of Whisper packages.
pub const ARCHITECTURE: &str = "whisper";

#[derive(Debug, thiserror::Error)]
pub enum WhisperError {
    #[error(transparent)]
    Mlx(#[from] transcribe_mlx::Error),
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
}

impl Default for WhisperOptions {
    fn default() -> Self {
        Self {
            device: Device::Gpu,
            compile: true,
            warmup: true,
            track_memory: false,
        }
    }
}

/// A loaded Whisper model; a `Send + Sync` handle to graphs living on the MLX thread.
pub struct Whisper {
    config: Config,
    info: ModelInfo,
    vocab: Vocab,
    model: Confined<Model>,
    stats: Stats,
}

/// Where the time of the last [`Transcriber::transcribe`] call went.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// 30 s windows encoded.
    pub windows: usize,
    /// Encoder time (log-mel front end included), all windows.
    pub encode: Duration,
    /// Language detection and token decoding time, all windows.
    pub decode: Duration,
    /// Generated tokens (without prompts and end-of-text).
    pub tokens: usize,
    /// Highest MLX active memory (bytes) while encoding a window, weights included; with
    /// [`WhisperOptions::track_memory`], else 0.
    pub encoder_peak_memory: usize,
    /// Highest MLX active memory (bytes) while decoding a window; with
    /// [`WhisperOptions::track_memory`], else 0.
    pub decoder_peak_memory: usize,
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
        let model = Confined::try_new({
            let config = config.clone();
            move || Model::load(&package, config, options)
        })?;
        Ok(Self {
            config,
            info,
            vocab,
            model,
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
    /// Decodes one window on the MLX thread and adds its timings to [`Whisper::stats`].
    fn window(&mut self, request: WindowRequest) -> Result<WindowOutput, WhisperError> {
        let output = self.model.with(move |model| model.window(request))?;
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

type Kv = (Array, Array);

/// The MLX side of [`Whisper`]; lives on the MLX thread.
struct Model {
    config: Config,
    track_memory: bool,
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
        let model = Self {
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
            let cross = model.encode(&[])?;
            let (logits, _) = model.step(
                &model.token(model.config.tokens.sot)?,
                0,
                model.empty_cache()?,
                &cross,
            )?;
            logits.eval()?;
        }
        Ok(model)
    }

    /// Encodes and decodes one window; detects the language first if none is given.
    fn window(&self, request: WindowRequest) -> Result<WindowOutput, WhisperError> {
        if self.track_memory {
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
        let language = match request.language {
            Some(code) => code,
            None => self.detect_language(&cross)?,
        };
        let prompt = self.prompt(&language, request.task, request.timestamps);
        let mut output = self.decode(&cross, &prompt, request.max_tokens, request.timestamps)?;
        output.language = language;
        output.encode = encode;
        output.decode = start.elapsed();
        output.encoder_peak_memory = encoder_peak_memory;
        if self.track_memory {
            output.decoder_peak_memory = memory::peak()?;
        }
        Ok(output)
    }

    fn token(&self, id: u32) -> Result<Array, WhisperError> {
        Ok(Array::from_slice(&[id as i32], &[1, 1])?)
    }

    fn empty_cache(&self) -> Result<Kv, WhisperError> {
        let d = &self.config.dims;
        let shape = [
            d.n_text_layer as i32,
            1,
            d.n_text_ctx as i32,
            d.n_text_state as i32,
        ];
        Ok((
            Array::zeros(&shape, self.dtype, &self.stream)?,
            Array::zeros(&shape, self.dtype, &self.stream)?,
        ))
    }

    /// Encodes one window (zero-padded to 30 s).
    fn encode(&self, window: &[f32]) -> Result<Kv, WhisperError> {
        let n = self.config.chunk_samples;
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

    /// One decoder step for `token` (`[1, 1]` int32) at `offset`; returns `[1, 1, n_vocab]` logits.
    fn step(
        &self,
        token: &Array,
        offset: usize,
        cache: Kv,
        cross: &Kv,
    ) -> Result<(Array, Kv), WhisperError> {
        let offset = Array::from_slice(&[offset as i32], &[1])?;
        let mut out = self
            .decoder
            .call(&[token, &offset, &cache.0, &cache.1, &cross.0, &cross.1])?
            .into_iter();
        match (out.next(), out.next(), out.next()) {
            (Some(logits), Some(k), Some(v)) => Ok((logits, (k, v))),
            _ => Err(WhisperError::Unsupported(
                "decoder must return logits, self_k, self_v".into(),
            )),
        }
    }

    /// Most likely language token after `<|startoftranscript|>`.
    fn detect_language(&self, cross: &Kv) -> Result<String, WhisperError> {
        let sot = self.token(self.config.tokens.sot)?;
        let (logits, _) = self.step(&sot, 0, self.empty_cache()?, cross)?;
        let logits = logits.to_vec::<f32>()?;
        Ok(self
            .config
            .languages
            .iter()
            .max_by(|a, b| logits[*a.1 as usize].total_cmp(&logits[*b.1 as usize]))
            .map(|(code, _)| code.clone())
            .unwrap_or_else(|| "en".to_owned()))
    }

    /// `<|startoftranscript|>`, then language and task on multilingual models, then
    /// `<|notimestamps|>` unless decoding timestamps.
    fn prompt(&self, language: &str, task: Task, timestamps: bool) -> Vec<u32> {
        let t = &self.config.tokens;
        let mut prompt = vec![t.sot];
        if self.config.multilingual {
            prompt.push(self.config.languages[language]);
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

    /// Greedy decoding of one window through the `sampler` graph (Whisper's suppression
    /// rules, and its timestamp rules if `timestamps`). Each step's graph is scheduled before
    /// the previous token is read back, so the host and the device overlap; the rules' state
    /// stays on the device.
    fn decode(
        &self,
        cross: &Kv,
        prompt: &[u32],
        max_tokens: usize,
        timestamps: bool,
    ) -> Result<WindowOutput, WhisperError> {
        let tokens_config = &self.config.tokens;
        let mut cache = self.empty_cache()?;
        let mut logits = None;
        let mut no_speech_prob = 0.0;
        for (offset, &id) in prompt.iter().enumerate() {
            let (l, c) = self.step(&self.token(id)?, offset, cache, cross)?;
            if id == tokens_config.sot {
                let probs = ops::softmax(&l, -1, &self.stream)?.to_vec::<f32>()?;
                no_speech_prob = probs[tokens_config.no_speech as usize];
            }
            (logits, cache) = (Some(l), c);
        }
        let mut logits = logits.expect("non-empty prompt");
        let mut offset = prompt.len();
        let max_tokens = max_tokens.min(self.config.dims.n_text_ctx.saturating_sub(offset));
        let flag = Array::from_slice(&[timestamps], &[1])?;
        let state = |value: i32| Array::from_slice(&[value], &[1]);
        // Tokens sampled, last, penultimate, last timestamp.
        let mut state = [state(0)?, state(-1)?, state(-1)?, state(-1)?];
        let mut output = WindowOutput {
            encoder_peak_memory: 0,
            decoder_peak_memory: 0,
            language: String::new(),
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
                let step = self.step(&next, offset, cache, cross)?;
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
