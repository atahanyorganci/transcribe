//! The Core ML side of [`super::Whisper`]: the package's three models.
//!
//! - `frontend` (CPU, float32), one function per encoder window (`audio_<samples>`):
//!   `audio [n] -> mel [1, n_mels, n / 160]`;
//! - `encoder` (Neural Engine, float16), the same functions: `mel -> (cross_k, cross_v)`
//!   `[n_text_layer, n / 320, n_text_state]` float16;
//! - `decoder` (Neural Engine, float16), stateful: one token per call,
//!   `(token [1, 1], offset [1], cross_mask [1, 1, 1, n_audio_ctx] f16) -> logits [1, n_vocab]
//!   f16`. Its states are the self-attention caches (`k_cache`, `v_cache`, written at
//!   `offset`) and the cross-attention keys and values (`cross_k`, `cross_v`, `n_audio_ctx`
//!   frames), which [`Model`] fills from the encoder for each window; frames past the window
//!   are masked by `cross_mask`.
//!
//! Prompts are decoded one token at a time, and Whisper's suppression and timestamp rules
//! run on the host ([`sample`]). The Python twin is `transcribe_models.whisper.Whisper`
//! (decoding in `transcribe_models.decode.whisper`).

use std::time::Instant;

use transcribe_core::Task;
use transcribe_coreml::{F16, Model as CoreMlModel, MultiArray, State};

use super::{Config, SpecialTokens, WhisperError, WhisperOptions, WindowOutput, WindowRequest};
use crate::{Stats, common::EncoderTimes, package::Package};

/// Version of the Core ML models' signatures this crate runs (`coreml_version`).
pub const COREML_VERSION: u32 = 1;
/// Additive attention mask of the cross-attention frames past the window.
const ATTN_MASK: f32 = -10_000.0;
/// `max_initial_timestamp` (1 s) in timestamp steps of 20 ms.
const MAX_INITIAL_TIMESTAMP: u32 = 50;

fn function_name(samples: usize) -> String {
    format!("audio_{samples}")
}

/// One encoder window length (samples) and its models.
struct Bucket {
    samples: usize,
    frontend: CoreMlModel,
    encoder: CoreMlModel,
}

pub(super) struct Model {
    config: Config,
    buckets: Vec<Bucket>,
    decoder: CoreMlModel,
    state: State,
    /// `[n_vocab]` logit bias: `-inf` for suppressed tokens, 0 elsewhere.
    suppress: Vec<f64>,
    /// `suppress` plus the blank/EOT suppression of the first sampled token.
    suppress_first: Vec<f64>,
    token: MultiArray,
    offset: MultiArray,
    /// The current window's `cross_mask`.
    mask: MultiArray,
    /// Timings of the current window.
    stats: Stats,
    /// Fastest encoder time per bucket (samples).
    encoder_times: EncoderTimes,
}

/// The timestamp rules' state: tokens sampled, the last and penultimate of them, and the
/// last timestamp sampled.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SamplerState {
    pub n: usize,
    pub last: Option<u32>,
    pub penultimate: Option<u32>,
    pub last_timestamp: Option<u32>,
}

impl SamplerState {
    /// The state after sampling `token`.
    pub fn after(self, token: u32, timestamp_begin: u32) -> Self {
        Self {
            n: self.n + 1,
            last: Some(token),
            penultimate: self.last,
            last_timestamp: if token >= timestamp_begin {
                Some(token)
            } else {
                self.last_timestamp
            },
        }
    }
}

fn logsumexp(values: impl Iterator<Item = f64> + Clone) -> f64 {
    let max = values.clone().fold(f64::NEG_INFINITY, f64::max);
    if max == f64::NEG_INFINITY {
        return max;
    }
    max + values.map(|v| (v - max).exp()).sum::<f64>().ln()
}

/// Greedy choice of the next token and its log-probability, as `whisper.decode` with
/// temperature 0: `logits` plus `bias` (`SuppressTokens`, and `SuppressBlank` on the first
/// step), and with `timestamps` the rules of `ApplyTimestampRules` (computed in `f64`, as
/// the Python twin does): `<|notimestamps|>` is suppressed; timestamps
/// come in pairs; they never decrease; the first token is a timestamp of at most 1 s; and
/// if the timestamps together are likelier than the best text token, a timestamp is forced.
/// The first highest score wins ties.
pub fn sample(
    tokens: &SpecialTokens,
    logits: &[f32],
    bias: &[f64],
    timestamps: bool,
    state: &SamplerState,
) -> (u32, f64) {
    let tb = tokens.timestamp_begin as usize;
    let mut scores: Vec<f64> = logits
        .iter()
        .zip(bias)
        .map(|(&l, &b)| f64::from(l) + b)
        .collect();
    if timestamps {
        let is_timestamp = |t: Option<u32>| t.is_some_and(|t| t as usize >= tb);
        let last_was = state.n >= 1 && is_timestamp(state.last);
        let penultimate_was = state.n < 2 || is_timestamp(state.penultimate);
        let lower = state.last_timestamp.map(|t| {
            if last_was && !penultimate_was {
                t as usize
            } else {
                t as usize + 1
            }
        });
        let eot = tokens.eot as usize;
        let max_initial = tb + MAX_INITIAL_TIMESTAMP as usize;
        for (id, score) in scores.iter_mut().enumerate() {
            let timestamp = id >= tb;
            let masked = id == tokens.no_timestamps as usize
                || (last_was && penultimate_was && timestamp)
                || (last_was && !penultimate_was && id < eot)
                || lower.is_some_and(|lower| timestamp && id < lower)
                || (state.n == 0 && (!timestamp || id > max_initial));
            if masked {
                *score = f64::NEG_INFINITY;
            }
        }
        let total = logsumexp(scores.iter().copied());
        let timestamp_logprob = logsumexp(scores[tb..].iter().map(|s| s - total));
        let text_logprob = scores[..tb]
            .iter()
            .map(|s| s - total)
            .fold(f64::NEG_INFINITY, f64::max);
        if timestamp_logprob > text_logprob {
            scores[..tb].fill(f64::NEG_INFINITY);
        }
    }
    let mut best = 0;
    for (id, &score) in scores.iter().enumerate() {
        if score > scores[best] {
            best = id;
        }
    }
    (
        best as u32,
        scores[best] - logsumexp(scores.iter().copied()),
    )
}

impl Model {
    pub(super) fn load(
        package: &Package,
        config: Config,
        options: &WhisperOptions,
    ) -> Result<Self, WhisperError> {
        if config.coreml_version != COREML_VERSION {
            return Err(WhisperError::Unsupported(format!(
                "Core ML version {} (this crate runs {COREML_VERSION}); re-export the model",
                config.coreml_version
            )));
        }
        let units = options.compute_units;
        let lengths = if options.short_windows && !config.audio_buckets.is_empty() {
            config.audio_buckets.clone()
        } else {
            vec![config.chunk_samples]
        };
        let buckets = lengths
            .into_iter()
            .map(|samples| {
                let function = Some(function_name(samples));
                Ok(Bucket {
                    samples,
                    frontend: package.load_model("frontend", function.clone(), units)?,
                    encoder: package.load_model("encoder", function, units)?,
                })
            })
            .collect::<Result<Vec<_>, WhisperError>>()?;
        let decoder = package.load_model("decoder", None, units)?;
        let state = decoder.new_state();
        let n_vocab = config.dims.n_vocab;
        let bias = |tokens: &[&[u32]]| {
            let mut values = vec![0f64; n_vocab];
            for &token in tokens.iter().copied().flatten() {
                values[token as usize] = f64::NEG_INFINITY;
            }
            values
        };
        let mut model = Self {
            suppress: bias(&[&config.suppress_tokens]),
            suppress_first: bias(&[&config.suppress_tokens, &config.suppress_blank]),
            token: MultiArray::from_slice(&[0i32], &[1, 1])?,
            offset: MultiArray::from_slice(&[0i32], &[1])?,
            mask: MultiArray::from_slice(
                &vec![F16::from_f32(0.0); config.dims.n_audio_ctx],
                &[1, 1, 1, config.dims.n_audio_ctx],
            )?,
            buckets,
            decoder,
            state,
            config,
            stats: Stats::default(),
            encoder_times: EncoderTimes::default(),
        };
        if options.warmup {
            // The first prediction of each model sets it up on its device.
            for k in 0..model.buckets.len() {
                model.encode(&vec![0.0; model.buckets[k].samples])?;
                model.step(model.config.tokens.sot, 0)?;
            }
            // First predictions are slow: they don't predict encoder times.
            model.encoder_times = EncoderTimes::default();
        }
        Ok(model)
    }

    /// Encodes one window, zero-padded to the shortest encoder length that holds it, and
    /// writes its cross-attention keys and values into the decoder's state.
    fn encode(&mut self, window: &[f32]) -> Result<(), WhisperError> {
        let bucket = &self.buckets[self.bucket(window.len())];
        let mut padded = vec![0f32; bucket.samples];
        let n = window.len().min(bucket.samples);
        padded[..n].copy_from_slice(&window[..n]);
        let start = Instant::now();
        let audio = MultiArray::from_slice(&padded, &[bucket.samples])?;
        let mel = bucket.frontend.predict(&[("audio", &audio)])?.get("mel")?;
        self.stats.frontend += start.elapsed();
        let start = Instant::now();
        let out = bucket.encoder.predict(&[("mel", &mel)])?;
        let cross_k = out.get("cross_k")?;
        let frames = cross_k.shape().get(1).copied().unwrap_or(0);
        self.state.copy_region_from("cross_k", &cross_k)?;
        self.state
            .copy_region_from("cross_v", &out.get("cross_v")?)?;
        let ctx = self.config.dims.n_audio_ctx;
        let mask: Vec<F16> = (0..ctx)
            .map(|i| F16::from_f32(if i < frames { 0.0 } else { ATTN_MASK }))
            .collect();
        self.mask.write(&mask)?;
        let samples = bucket.samples;
        self.encoder_times.record(samples, start.elapsed());
        self.stats.encode += start.elapsed();
        Ok(())
    }

    /// Index of the shortest encoder length that holds `samples`, or of the longest.
    fn bucket(&self, samples: usize) -> usize {
        self.buckets
            .iter()
            .position(|b| b.samples >= samples)
            .unwrap_or(self.buckets.len() - 1)
    }

    /// When a [`crate::common::Boost`] should start before encoding a window of `samples`.
    pub(super) fn boost_delay(&self, samples: usize) -> std::time::Duration {
        self.encoder_times
            .delay(self.buckets[self.bucket(samples)].samples)
    }

    /// Decodes `token` at `offset` (writing its keys and values); returns the logits.
    fn step(&mut self, token: u32, offset: usize) -> Result<Vec<f32>, WhisperError> {
        self.token.write(&[token as i32])?;
        self.offset.write(&[offset as i32])?;
        let (decoder, state) = (&self.decoder, &mut self.state);
        let inputs = [
            ("token", &self.token),
            ("offset", &self.offset),
            ("cross_mask", &self.mask),
        ];
        let out = self
            .stats
            .decoder_call(|| decoder.predict_with_state(&inputs, state))?;
        Ok(out.get("logits")?.to_f32()?)
    }

    /// Encodes and decodes one window.
    pub(super) fn window(&mut self, request: WindowRequest) -> Result<WindowOutput, WhisperError> {
        self.stats = Stats {
            windows: 1,
            ..Stats::default()
        };
        self.encode(&request.samples)?;
        let start = Instant::now();
        let mut output = self.decode(
            request.language,
            request.task,
            request.max_tokens,
            request.timestamps,
        )?;
        self.stats.decode += start.elapsed();
        output.stats = self.stats;
        Ok(output)
    }

    /// Prompts token by token (detecting the language from the `<|startoftranscript|>`
    /// logits on multilingual models without a `language`), then decodes greedily with
    /// [`sample`].
    fn decode(
        &mut self,
        language: Option<String>,
        task: Task,
        max_tokens: usize,
        timestamps: bool,
    ) -> Result<WindowOutput, WhisperError> {
        let tokens = self.config.tokens;
        let first = self.step(tokens.sot, 0)?;
        let language = match language {
            None if self.config.multilingual => super::best_language(&self.config, &first),
            language => language.unwrap_or_else(|| "en".to_owned()),
        };
        let prompt = super::prompt(&self.config, &language, task, timestamps);
        let mut logits = first.clone();
        for (offset, &token) in prompt.iter().enumerate().skip(1) {
            logits = self.step(token, offset)?;
        }
        let max = first.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exp: Vec<f64> = first.iter().map(|&l| f64::from(l - max).exp()).collect();
        let no_speech_prob = exp[tokens.no_speech as usize] / exp.iter().sum::<f64>();
        let mut offset = prompt.len();
        let max_tokens = max_tokens.min(self.config.dims.n_text_ctx.saturating_sub(offset));
        let mut output = WindowOutput {
            language,
            tokens: Vec::new(),
            sum_logprob: 0.0,
            no_speech_prob: no_speech_prob as f32,
            stats: Stats::default(),
        };
        let mut state = SamplerState::default();
        let mut sum_logprob = 0f64;
        while output.tokens.len() < max_tokens {
            let bias = if output.tokens.is_empty() {
                &self.suppress_first
            } else {
                &self.suppress
            };
            let (token, logprob) = sample(&tokens, &logits, bias, timestamps, &state);
            sum_logprob += logprob;
            if token == tokens.eot {
                break;
            }
            output.tokens.push(token);
            state = state.after(token, tokens.timestamp_begin);
            if output.tokens.len() == max_tokens {
                break;
            }
            logits = self.step(token, offset)?;
            offset += 1;
        }
        output.sum_logprob = sum_logprob as f32;
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tokens() -> SpecialTokens {
        SpecialTokens {
            eot: 3,
            sot: 4,
            transcribe: 5,
            translate: 6,
            no_timestamps: 7,
            no_speech: 8,
            sot_prev: 9,
            sot_lm: 10,
            timestamp_begin: 10,
        }
    }

    #[test]
    fn samples_greedily_with_the_timestamp_rules() {
        let t = tokens();
        let bias = vec![0.0; 80];
        let mut logits = vec![0f32; 80];
        logits[1] = 5.0;
        logits[70] = 9.0; // a timestamp past `max_initial_timestamp` (index 60)
        let state = SamplerState::default();
        // Without timestamps: the best token.
        assert_eq!(sample(&t, &logits, &bias, false, &state).0, 70);
        // First step with timestamps: a timestamp of at most 1 s (ids 10..=60), the first
        // on ties.
        assert_eq!(sample(&t, &logits, &bias, true, &state).0, 10);
        // After text, then a timestamp: a timestamp must follow (or EOT); not lower than 12.
        let state = SamplerState::default()
            .after(12, 10)
            .after(1, 10)
            .after(15, 10);
        logits[13] = 20.0;
        logits[16] = 4.0;
        assert_eq!(sample(&t, &logits, &bias, true, &state).0, 70);
        logits[70] = -9.0;
        assert_eq!(sample(&t, &logits, &bias, true, &state).0, 16);
        // After two timestamps: text (or EOT).
        let state = state.after(16, 10);
        assert_eq!(sample(&t, &logits, &bias, true, &state).0, 1);
        // Suppressed tokens are never chosen; the log-probability is finite.
        let mut bias = bias;
        bias[1] = f64::NEG_INFINITY;
        let (token, logprob) = sample(&t, &logits, &bias, false, &SamplerState::default());
        assert_eq!(token, 13);
        assert!(logprob.is_finite() && logprob <= 0.0);
    }
}
