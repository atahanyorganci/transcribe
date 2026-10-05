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
use transcribe_coreml::{ComputeUnits, DataType, F16, Model as CoreMlModel, MultiArray, State};

use super::{Config, SpecialTokens, WhisperError, WhisperOptions, WindowOutput, WindowRequest};
use crate::{
    Stats,
    common::{EncoderTimes, OnDemand, Residency, StepTimes, lengths_on_demand},
    package::Package,
    profile::{guard, span},
};

/// Version of the Core ML models' signatures the exporter writes (`coreml_version`).
pub const COREML_VERSION: u32 = 3;
/// Versions this crate runs: 1 (self-attention caches of `n_text_ctx` positions, blended
/// with a one-hot mask), 2 (`decoder_positions`, written in place, decision `REC-0029`) and
/// 3 (multilingual packages add a `prompt` model, decision `REC-0031`).
pub const COREML_VERSIONS: &[u32] = &[1, 2, COREML_VERSION];
/// The language a prompt block assumes when it has to detect one (`REC-0031`).
const GUESSED_LANGUAGE: &str = "en";
/// Additive attention mask of the cross-attention frames past the window.
const ATTN_MASK: f32 = -10_000.0;
/// `max_initial_timestamp` (1 s) in timestamp steps of 20 ms.
const MAX_INITIAL_TIMESTAMP: u32 = 50;

fn function_name(samples: usize) -> String {
    format!("audio_{samples}")
}

/// One encoder window length (samples), its models (loaded when first needed, decision
/// `DARWIN-0004`) and the front end's audio input, padded in place for every window.
struct Bucket {
    samples: usize,
    models: OnDemand<BucketModels>,
    audio: MultiArray,
}

struct BucketModels {
    frontend: CoreMlModel,
    encoder: CoreMlModel,
}

impl BucketModels {
    fn load(
        package: &Package,
        samples: usize,
        units: Option<ComputeUnits>,
    ) -> Result<Self, WhisperError> {
        span("encoder.load", || {
            let function = Some(function_name(samples));
            Ok(Self {
                frontend: package.load_model("frontend", function.clone(), units)?,
                encoder: package.load_model("encoder", function, units)?,
            })
        })
    }
}

pub(super) struct Model {
    package: Box<Package>,
    units: Option<ComputeUnits>,
    /// Which input lengths stay loaded (decision `DARWIN-0005`).
    residency: Residency,
    config: Config,
    buckets: Vec<Bucket>,
    decoder: CoreMlModel,
    /// The prompt block (version 3, multilingual), for windows encoded at
    /// `config.prompt_samples`.
    prompt: Option<CoreMlModel>,
    /// The last window's encoder length (samples) and cross-attention keys and values
    /// (Core ML's arrays, passed on to the prompt block without copying), kept from the
    /// encoder until the prompt is decoded, for windows at `config.prompt_samples`.
    encoded: Option<(usize, MultiArray, MultiArray)>,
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
    /// Fastest decoder step.
    step_times: StepTimes,
    /// The last step's logits.
    logits: Vec<f32>,
    /// The sampler's scratch ([`sample_into`]).
    scores: Vec<f64>,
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

#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    /// vForce: `y[i] = exp(x[i])` for `*n` elements.
    fn vvexp(y: *mut f64, x: *const f64, n: *const i32);
}

/// `log(Σ exp(v))` in `f64`, the exponentials vectorized (vForce).
fn logsumexp(values: &[f64]) -> f64 {
    let mut max = f64::NEG_INFINITY;
    for &v in values {
        if v > max {
            max = v;
        }
    }
    logsumexp_with_max(values, max)
}

/// [`logsumexp`] of `values` whose largest is `max`.
fn logsumexp_with_max(values: &[f64], max: f64) -> f64 {
    if max == f64::NEG_INFINITY {
        return max;
    }
    const BLOCK: usize = 1024;
    let (mut shifted, mut exps) = ([0f64; BLOCK], [0f64; BLOCK]);
    let mut sum = 0f64;
    for chunk in values.chunks(BLOCK) {
        for (to, &v) in shifted.iter_mut().zip(chunk) {
            *to = v - max;
        }
        let n = chunk.len() as i32;
        // SAFETY: both buffers hold at least `n` elements.
        unsafe { vvexp(exps.as_mut_ptr(), shifted.as_ptr(), &n) };
        sum += exps[..chunk.len()].iter().sum::<f64>();
    }
    max + sum.ln()
}

/// Index of the first highest value (0 if none is above `-inf`).
fn argmax(values: &[f64]) -> usize {
    let (mut best, mut score) = (0, f64::NEG_INFINITY);
    for (id, &v) in values.iter().enumerate() {
        if v > score {
            (best, score) = (id, v);
        }
    }
    best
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
    sample_into(
        tokens,
        logits,
        bias,
        timestamps,
        state,
        true,
        &mut Vec::new(),
    )
}

/// [`sample`] with `scores` as its scratch buffer, kept from call to call. The rules need no
/// log-sum-exp over the whole vocabulary: the timestamps are likelier than the best text
/// token when the log-sum-exp of their scores exceeds that token's score (the common
/// normalizer cancels), and the log-probability's normalizer is then the timestamps'
/// log-sum-exp. Otherwise the log-probability needs the whole vocabulary's; without
/// `logprob` it is NaN.
pub fn sample_into(
    tokens: &SpecialTokens,
    logits: &[f32],
    bias: &[f64],
    timestamps: bool,
    state: &SamplerState,
    logprob: bool,
    scores: &mut Vec<f64>,
) -> (u32, f64) {
    let tb = tokens.timestamp_begin as usize;
    scores.clear();
    scores.extend(logits.iter().zip(bias).map(|(&l, &b)| f64::from(l) + b));
    if timestamps {
        let n = scores.len();
        let is_timestamp = |t: Option<u32>| t.is_some_and(|t| t as usize >= tb);
        let last_was = state.n >= 1 && is_timestamp(state.last);
        let penultimate_was = state.n < 2 || is_timestamp(state.penultimate);
        let mask = |scores: &mut [f64], range: std::ops::Range<usize>| {
            scores[range.start.min(n)..range.end.min(n)].fill(f64::NEG_INFINITY);
        };
        scores[tokens.no_timestamps as usize] = f64::NEG_INFINITY;
        if last_was && penultimate_was {
            mask(scores, tb..n);
        }
        if last_was && !penultimate_was {
            mask(scores, 0..tokens.eot as usize);
        }
        if let Some(t) = state.last_timestamp {
            let lower = if last_was && !penultimate_was {
                t as usize
            } else {
                t as usize + 1
            };
            mask(scores, tb..lower);
        }
        if state.n == 0 {
            mask(scores, 0..tb);
            mask(scores, tb + MAX_INITIAL_TIMESTAMP as usize + 1..n);
        }
        let timestamp_total = logsumexp(&scores[tb..]);
        let text = argmax(&scores[..tb]);
        let timestamp = tb + argmax(&scores[tb..]);
        if timestamp_total > scores[text] {
            return (timestamp as u32, scores[timestamp] - timestamp_total);
        }
        let best = if scores[timestamp] > scores[text] {
            timestamp
        } else {
            text
        };
        return (best as u32, log_probability(scores, best, logprob));
    }
    let best = argmax(scores);
    (best as u32, log_probability(scores, best, logprob))
}

/// Log-probability of `scores[best]`, the largest score; NaN unless `wanted`.
fn log_probability(scores: &[f64], best: usize, wanted: bool) -> f64 {
    if wanted {
        scores[best] - logsumexp_with_max(scores, scores[best])
    } else {
        f64::NAN
    }
}

impl Model {
    pub(super) fn load(
        package: &Package,
        config: Config,
        options: &WhisperOptions,
    ) -> Result<Self, WhisperError> {
        if !COREML_VERSIONS.contains(&config.coreml_version) {
            return Err(WhisperError::Unsupported(format!(
                "Core ML version {} (this crate runs {COREML_VERSIONS:?}); re-export the model",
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
                Ok(Bucket {
                    samples,
                    models: OnDemand::default(),
                    audio: MultiArray::zeros(&[samples], DataType::Float32)?,
                })
            })
            .collect::<Result<Vec<_>, WhisperError>>()?;
        let decoder = package.load_model("decoder", None, units)?;
        let state = decoder.new_state();
        let prompt = match (config.prompt_tokens, config.prompt_samples) {
            (Some(_), Some(_)) if config.coreml_version >= 3 => {
                Some(package.load_model("prompt", None, units)?)
            }
            _ => None,
        };
        let n_vocab = config.dims.n_vocab;
        let bias = |tokens: &[&[u32]]| {
            let mut values = vec![0f64; n_vocab];
            for &token in tokens.iter().copied().flatten() {
                values[token as usize] = f64::NEG_INFINITY;
            }
            values
        };
        // Lengths a model drops load again from Core ML's compile cache, if the package's
        // Neural Engine functions fit it; otherwise every length stays loaded.
        let residency = if lengths_on_demand(package) {
            Residency::new(options.loaded_lengths)
        } else {
            Residency::unlimited()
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
            package: Box::new(package.clone()),
            units,
            residency,
            buckets,
            decoder,
            prompt,
            encoded: None,
            state,
            config,
            stats: Stats::default(),
            encoder_times: EncoderTimes::default(),
            step_times: StepTimes::default(),
            logits: Vec::new(),
            scores: Vec::new(),
        };
        if options.warmup {
            // Every length once, longest first: Core ML compiles a function on its first
            // load and sets it up on its first prediction; the residency then keeps the
            // shortest (DARWIN-0004, DARWIN-0005), and a window or `prepare` loads another.
            for k in (0..model.buckets.len()).rev() {
                model.encode(&vec![0.0; model.buckets[k].samples])?;
                model.warm_prompt()?;
                model.step(model.config.tokens.sot, 0)?;
            }
            // First predictions are slow: they don't predict encoder times.
            model.encoder_times = EncoderTimes::default();
            model.step_times = StepTimes::default();
        }
        Ok(model)
    }

    /// Encodes one window, zero-padded to the shortest encoder length that holds it, and
    /// writes its cross-attention keys and values into the decoder's state.
    fn encode(&mut self, window: &[f32]) -> Result<(), WhisperError> {
        // The last window's encoder outputs, if kept, aren't needed any more.
        self.encoded = None;
        let k = self.bucket(window.len());
        for evicted in self.residency.touch(k) {
            self.buckets[evicted].models.unload();
        }
        let (package, units) = (&self.package, self.units);
        let bucket = &mut self.buckets[k];
        let samples = bucket.samples;
        let models = bucket
            .models
            .load(|| BucketModels::load(package, samples, units))?;
        let start = Instant::now();
        let audio = &bucket.audio;
        span("frontend.input", || {
            audio.write_padded(&window[..window.len().min(samples)])
        })?;
        let features = span("frontend.predict", || {
            models.frontend.predict(&[("audio", audio)])
        })?;
        let mel = span("frontend.output", || features.get("mel"))?;
        self.stats.frontend += start.elapsed();
        let start = Instant::now();
        let out = span("encoder.predict", || {
            models.encoder.predict(&[("mel", &mel)])
        })?;
        let handover = guard("encoder.handover");
        let (cross_k, cross_v) = (out.get("cross_k")?, out.get("cross_v")?);
        let frames = cross_k.shape().get(1).copied().unwrap_or(0);
        self.state.copy_region_from("cross_k", &cross_k)?;
        self.state.copy_region_from("cross_v", &cross_v)?;
        if self.prompt.is_some() && Some(samples) == self.config.prompt_samples {
            self.encoded = Some((samples, cross_k, cross_v));
        }
        let ctx = self.config.dims.n_audio_ctx;
        let mask: Vec<F16> = (0..ctx)
            .map(|i| F16::from_f32(if i < frames { 0.0 } else { ATTN_MASK }))
            .collect();
        self.mask.write(&mask)?;
        drop(handover);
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

    /// Whether a [`crate::common::Boost`] pays off for this model's decoder steps.
    pub(super) fn boost_useful(&self) -> bool {
        self.step_times.boost()
    }

    /// Decodes `token` at `offset` (writing its keys and values) into [`Model::logits`].
    fn step(&mut self, token: u32, offset: usize) -> Result<(), WhisperError> {
        span("decoder.input", || {
            self.token.write(&[token as i32])?;
            self.offset.write(&[offset as i32])
        })?;
        let (decoder, state) = (&self.decoder, &mut self.state);
        let inputs = [
            ("token", &self.token),
            ("offset", &self.offset),
            ("cross_mask", &self.mask),
        ];
        let out = self.stats.decoder_call(|| {
            span("decoder.predict", || {
                decoder.predict_with_state(&inputs, state)
            })
        })?;
        span("decoder.output", || {
            out.get("logits")?.read_f32_into(&mut self.logits)
        })?;
        Ok(())
    }

    /// The prompt block's tokens if the package has a prompt model and the last window was
    /// encoded at its length.
    fn block_tokens(&self) -> Option<usize> {
        let samples = self.encoded.as_ref().map(|(samples, ..)| *samples);
        self.config.prompt_tokens.filter(|_| {
            self.prompt.is_some()
                && self.config.multilingual
                && samples.is_some()
                && samples == self.config.prompt_samples
        })
    }

    /// The prompt block (version 3): `prompt` at offsets 0 to `prompt.len() - 1` in one call
    /// against the last window's encoder outputs, its keys and values written into the
    /// decoder's caches. The logits of the last position go into [`Model::logits`], the
    /// first position's (after `<|startoftranscript|>`) into `first`.
    fn prompt_block(&mut self, prompt: &[u32], first: &mut Vec<f32>) -> Result<(), WhisperError> {
        let (Some(model), Some((_, cross_k, cross_v))) = (&self.prompt, &self.encoded) else {
            return Err(WhisperError::Unsupported("no prompt model".into()));
        };
        let tokens = span("decoder.input", || {
            let tokens: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
            MultiArray::from_slice(&tokens, &[1, prompt.len()])
        })?;
        let inputs = [
            ("tokens", &tokens),
            ("cross_k", cross_k),
            ("cross_v", cross_v),
        ];
        let out = self
            .stats
            .decoder_call(|| span("decoder.prompt", || model.predict(&inputs)))?;
        span("decoder.output", || {
            self.state.copy_region_from("k_cache", &out.get("k")?)?;
            self.state.copy_region_from("v_cache", &out.get("v")?)?;
            out.get("logits")?.read_f32_into(&mut self.logits)?;
            let vocab = self.config.dims.n_vocab;
            first.clear();
            first.extend_from_slice(&self.logits[..vocab]);
            self.logits.drain(..(prompt.len() - 1) * vocab);
            Ok::<_, WhisperError>(())
        })
    }

    /// Runs the prompt block once if it applies to the last window (its first prediction
    /// sets it up).
    fn warm_prompt(&mut self) -> Result<(), WhisperError> {
        if let Some(n) = self.block_tokens() {
            let prompt = super::prompt(&self.config, GUESSED_LANGUAGE, Task::Transcribe, true);
            self.prompt_block(&prompt[..n], &mut Vec::new())?;
        }
        self.encoded = None;
        Ok(())
    }

    /// Encodes `samples` of silence at the encoder length that holds them and runs the
    /// prompt block (if the package has one) and one decoder step.
    pub(super) fn prepare(&mut self, samples: usize) -> Result<(), WhisperError> {
        self.encode(&vec![0.0; samples.max(1)])?;
        self.warm_prompt()?;
        self.step(self.config.tokens.sot, 0)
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
        self.step_times.record(&self.stats);
        output.stats = self.stats;
        Ok(output)
    }

    /// Prompts (in one call with a prompt block, else token by token; the
    /// `<|startoftranscript|>` logits detect the language on multilingual models without a
    /// `language`), then decodes greedily with [`sample`].
    fn decode(
        &mut self,
        language: Option<String>,
        task: Task,
        max_tokens: usize,
        timestamps: bool,
    ) -> Result<WindowOutput, WhisperError> {
        let tokens = self.config.tokens;
        let (language, prompt, first) = match self.block_tokens() {
            // One call for the block (`REC-0031`). Detecting the language, the block assumes
            // `GUESSED_LANGUAGE`: its first position doesn't see the later tokens, so its
            // logits are `<|startoftranscript|>`'s, and the block runs again if they pick
            // another language.
            Some(n) => {
                let guess = language
                    .clone()
                    .unwrap_or_else(|| GUESSED_LANGUAGE.to_owned());
                let mut prompt = super::prompt(&self.config, &guess, task, timestamps);
                let mut first = Vec::new();
                self.prompt_block(&prompt[..n], &mut first)?;
                let language = match language {
                    Some(language) => language,
                    None => {
                        let detected = super::best_language(&self.config, &first);
                        if detected != guess {
                            prompt = super::prompt(&self.config, &detected, task, timestamps);
                            self.prompt_block(&prompt[..n], &mut Vec::new())?;
                        }
                        detected
                    }
                };
                for (offset, &token) in prompt.iter().enumerate().skip(n) {
                    self.step(token, offset)?;
                }
                (language, prompt, first)
            }
            None => {
                self.step(tokens.sot, 0)?;
                let first = self.logits.clone();
                let language = match language {
                    None if self.config.multilingual => super::best_language(&self.config, &first),
                    language => language.unwrap_or_else(|| "en".to_owned()),
                };
                let prompt = super::prompt(&self.config, &language, task, timestamps);
                for (offset, &token) in prompt.iter().enumerate().skip(1) {
                    self.step(token, offset)?;
                }
                (language, prompt, first)
            }
        };
        self.encoded = None;
        self.scores.clear();
        self.scores.extend(first.iter().map(|&l| f64::from(l)));
        let no_speech_prob =
            (self.scores[tokens.no_speech as usize] - logsumexp(&self.scores)).exp();
        // The log-probabilities only decide whether a likely-silent window is silent.
        let logprob = no_speech_prob > f64::from(super::segments::NO_SPEECH_THRESHOLD);
        let mut offset = prompt.len();
        let max_tokens = max_tokens.min(self.config.decoder_positions().saturating_sub(offset));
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
            let sampling = guard("decoder.sample");
            let (token, logprob) = sample_into(
                &tokens,
                &self.logits,
                bias,
                timestamps,
                &state,
                logprob,
                &mut self.scores,
            );
            drop(sampling);
            sum_logprob += logprob;
            if token == tokens.eot {
                break;
            }
            output.tokens.push(token);
            state = state.after(token, tokens.timestamp_begin);
            if output.tokens.len() == max_tokens {
                break;
            }
            self.step(token, offset)?;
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
