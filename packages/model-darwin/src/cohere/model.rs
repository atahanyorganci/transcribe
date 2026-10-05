//! The Core ML side of [`super::Cohere`]: the package's models.
//!
//! - `frontend` (CPU, float32), one function per audio bucket (`audio_<samples>`):
//!   `(audio [n], length [1]) -> (mel [1, n_mels, n / 160 + 1], mel_length [1])`;
//! - `encoder_0` … `encoder_<k - 1>` (Neural Engine), the same functions: the FastConformer
//!   in segments of layers. The first takes `(mel, mel_length)`, later ones `(hidden,
//!   mel_length)`; the last returns `(cross_k, cross_v [dec_layers, frames, dec_model])`, the
//!   others `hidden_out`;
//! - `prompt` (Neural Engine, Core ML version 2), the same functions: the decoder over the
//!   whole prompt, `(tokens [1, prompt_tokens], cross_k, cross_v, cross_mask [1, 1, 1,
//!   frames]) -> (logits [1, vocab], k, v [dec_layers, prompt_tokens, dec_model])`; the host
//!   writes `k`, `v` into the decoder's caches;
//! - `decoder` (Neural Engine), stateful, one token per call: `(token [1, 1], offset [1],
//!   cross_mask [1, 1, 1, max_frames]) -> logits [1, vocab]`.
//!
//! `transcribe_models.cohere.Cohere` (Python) is its twin (decoding in
//! `transcribe_models.decode.cohere`).

use std::time::Instant;

use transcribe_coreml::{ComputeUnits, DataType, F16, Model as CoreMlModel, MultiArray, State};

use super::{CohereError, CohereOptions, Config};
use crate::{
    Stats,
    common::{EncoderTimes, OnDemand, Residency, StepTimes, argmax, lengths_on_demand},
    package::Package,
    profile::{guard, span},
};

/// Version of the Core ML models' signatures the exporter writes (`coreml_version`).
pub const COREML_VERSION: u32 = 2;
/// Versions this crate runs: 1 (the prompt token by token; caches blended with a one-hot
/// mask) and 2 (a `prompt` model; caches written in place, decision `REC-0029`).
pub const COREML_VERSIONS: &[u32] = &[1, COREML_VERSION];
/// Added to the cross-attention scores of frames past the chunk.
const ATTN_MASK: f32 = -10_000.0;

pub(super) fn function_name(samples: usize) -> String {
    format!("audio_{samples}")
}

/// One audio bucket: its length (samples), its models (loaded when first needed, decision
/// `DARWIN-0004`) and the front end's audio input, padded in place for every chunk.
struct Bucket {
    samples: usize,
    models: OnDemand<BucketModels>,
    audio: MultiArray,
}

struct BucketModels {
    frontend: CoreMlModel,
    encoders: Vec<CoreMlModel>,
    /// The prompt block (version 2).
    prompt: Option<CoreMlModel>,
}

impl BucketModels {
    fn load(
        package: &Package,
        config: &Config,
        samples: usize,
        units: Option<ComputeUnits>,
    ) -> Result<Self, CohereError> {
        span("encoder.load", || {
            let function = Some(function_name(samples));
            Ok(Self {
                frontend: package.load_model("frontend", function.clone(), units)?,
                encoders: (0..config.encoder_segments)
                    .map(|k| package.load_model(&format!("encoder_{k}"), function.clone(), units))
                    .collect::<Result<_, _>>()?,
                prompt: config
                    .prompt_tokens
                    .map(|_| package.load_model("prompt", function.clone(), units))
                    .transpose()?,
            })
        })
    }
}

/// The last encoded chunk, for the prompt block: its bucket, the encoder's cross-attention
/// keys and values (Core ML's arrays, passed on without copying) and its valid frames.
struct Encoded {
    bucket: usize,
    cross_k: MultiArray,
    cross_v: MultiArray,
    valid: usize,
}

/// Tokens and timings of one chunk.
pub(super) struct ChunkOutput {
    pub tokens: Vec<u32>,
    pub stats: Stats,
}

pub(super) struct Model {
    package: Box<Package>,
    units: Option<ComputeUnits>,
    /// Which input lengths stay loaded (decision `DARWIN-0005`).
    residency: Residency,
    config: Config,
    buckets: Vec<Bucket>,
    decoder: CoreMlModel,
    state: State,
    token: MultiArray,
    offset: MultiArray,
    mask: MultiArray,
    /// Timings of the current chunk.
    stats: Stats,
    /// Fastest encoder time per bucket (samples).
    encoder_times: EncoderTimes,
    /// Fastest decoder step.
    step_times: StepTimes,
    /// The last step's logits.
    logits: Vec<f32>,
    encoded: Option<Encoded>,
    /// The front end's length input.
    length: MultiArray,
}

impl Model {
    pub(super) fn load(
        package: &Package,
        config: Config,
        options: &CohereOptions,
    ) -> Result<Self, CohereError> {
        if !COREML_VERSIONS.contains(&config.coreml_version) {
            return Err(CohereError::Unsupported(format!(
                "Core ML version {} (this crate runs {COREML_VERSIONS:?}); re-export the model",
                config.coreml_version
            )));
        }
        let units = options.compute_units;
        let buckets = config
            .audio_buckets
            .iter()
            .map(|&samples| {
                Ok(Bucket {
                    samples,
                    models: OnDemand::default(),
                    audio: MultiArray::zeros(&[samples], DataType::Float32)?,
                })
            })
            .collect::<Result<Vec<_>, CohereError>>()?;
        let decoder = package.load_model("decoder", None, units)?;
        let state = decoder.new_state();
        let frames = config.max_frames;
        // Lengths a model drops load again from Core ML's compile cache, if the package's
        // Neural Engine functions fit it; otherwise every length stays loaded.
        let residency = if lengths_on_demand(package) {
            Residency::new(options.loaded_lengths)
        } else {
            Residency::unlimited()
        };
        let mut model = Self {
            token: MultiArray::from_slice(&[0i32], &[1, 1])?,
            offset: MultiArray::from_slice(&[0i32], &[1])?,
            mask: MultiArray::from_slice(&vec![F16::from_f32(0.0); frames], &[1, 1, 1, frames])?,
            package: Box::new(package.clone()),
            units,
            residency,
            buckets,
            decoder,
            state,
            config,
            stats: Stats::default(),
            encoder_times: EncoderTimes::default(),
            step_times: StepTimes::default(),
            logits: Vec::new(),
            encoded: None,
            length: MultiArray::zeros(&[1], DataType::Int32)?,
        };
        if options.warmup {
            // Every length once, longest first: Core ML compiles a function on its first
            // load and sets it up on its first prediction; the residency then keeps the
            // shortest (DARWIN-0004, DARWIN-0005), and a chunk or `prepare` loads another.
            let first = model
                .config
                .prompts
                .values()
                .next()
                .and_then(|p| p.first().copied());
            let prompt = model.config.prompts.values().next().cloned();
            for k in (0..model.buckets.len()).rev() {
                model.encode(&vec![0.0; model.buckets[k].samples])?;
                if let Some(prompt) = &prompt {
                    model.prompt(prompt)?;
                }
                model.step(first.unwrap_or(0), 0)?;
            }
            // First predictions are slow: they don't predict encoder times.
            model.encoder_times = EncoderTimes::default();
            model.step_times = StepTimes::default();
        }
        Ok(model)
    }

    /// Encodes one chunk (at most the largest bucket), zero-padded to the shortest bucket
    /// that holds it, and writes its cross-attention keys and values into the decoder's
    /// state; the mask lets the decoder attend to the chunk's valid frames only.
    fn encode(&mut self, samples: &[f32]) -> Result<(), CohereError> {
        let index = self.bucket(samples.len())?;
        for evicted in self.residency.touch(index) {
            self.buckets[evicted].models.unload();
        }
        let (package, config, units) = (&self.package, &self.config, self.units);
        let bucket = &mut self.buckets[index];
        let bucket_samples = bucket.samples;
        let models = bucket
            .models
            .load(|| BucketModels::load(package, config, bucket_samples, units))?;
        let start = Instant::now();
        let (audio, length) = (&bucket.audio, &self.length);
        span("frontend.input", || {
            audio.write_padded(samples)?;
            length.write(&[samples.len() as i32])
        })?;
        let features = span("frontend.predict", || {
            models
                .frontend
                .predict(&[("audio", audio), ("length", length)])
        })?;
        let (mut hidden, mel_length) = span("frontend.output", || {
            Ok::<_, CohereError>((features.get("mel")?, features.get("mel_length")?))
        })?;
        self.stats.frontend += start.elapsed();
        let start = Instant::now();
        let last = models.encoders.len() - 1;
        const SEGMENTS: [&str; 4] = [
            "encoder.predict.0",
            "encoder.predict.1",
            "encoder.predict.2",
            "encoder.predict.3",
        ];
        for (k, segment) in models.encoders.iter().enumerate() {
            let input = if k == 0 { "mel" } else { "hidden" };
            let out = span(SEGMENTS[k.min(3)], || {
                segment.predict(&[(input, &hidden), ("mel_length", &mel_length)])
            })?;
            if k < last {
                hidden = span("encoder.output", || out.get("hidden_out"))?;
            } else {
                let _handover = guard("encoder.handover");
                let (cross_k, cross_v) = (out.get("cross_k")?, out.get("cross_v")?);
                self.state.copy_region_from("cross_k", &cross_k)?;
                self.state.copy_region_from("cross_v", &cross_v)?;
                self.encoded = Some(Encoded {
                    bucket: index,
                    cross_k,
                    cross_v,
                    valid: self.config.valid_frames(samples.len()),
                });
            }
        }
        let valid = self.config.valid_frames(samples.len());
        let mask: Vec<F16> = (0..self.config.max_frames)
            .map(|i| F16::from_f32(if i < valid { 0.0 } else { ATTN_MASK }))
            .collect();
        self.mask.write(&mask)?;
        self.encoder_times.record(bucket_samples, start.elapsed());
        self.stats.encode += start.elapsed();
        Ok(())
    }

    /// Index of the shortest bucket that holds `samples`.
    fn bucket(&self, samples: usize) -> Result<usize, CohereError> {
        self.buckets
            .iter()
            .position(|b| b.samples >= samples)
            .ok_or_else(|| CohereError::Unsupported("chunk longer than the largest bucket".into()))
    }

    /// When a [`crate::common::Boost`] should start before encoding a chunk of `samples`.
    pub(super) fn boost_delay(&self, samples: usize) -> std::time::Duration {
        self.bucket(samples).map_or(std::time::Duration::ZERO, |k| {
            self.encoder_times.delay(self.buckets[k].samples)
        })
    }

    /// Whether a [`crate::common::Boost`] pays off for this model's decoder steps.
    pub(super) fn boost_useful(&self) -> bool {
        self.step_times.boost()
    }

    /// Decodes `token` at `offset` (writing its keys and values) into [`Model::logits`].
    fn step(&mut self, token: u32, offset: usize) -> Result<(), CohereError> {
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

    /// The prompt block (version 2 packages, prompts of `prompt_tokens`): the whole prompt
    /// at offsets 0 to `prompt.len() - 1` in one call over the last encoded chunk, its keys
    /// and values written into the decoder's caches and the logits after it into
    /// [`Model::logits`]. `false` (nothing done) if the package has no prompt block.
    fn prompt(&mut self, prompt: &[u32]) -> Result<bool, CohereError> {
        let Some(encoded) = &self.encoded else {
            return Ok(false);
        };
        let models = self.buckets[encoded.bucket].models.loaded();
        let Some(model) = models.and_then(|m| m.prompt.as_ref()) else {
            return Ok(false);
        };
        if self.config.prompt_tokens != Some(prompt.len()) {
            return Ok(false);
        }
        let (tokens, mask) = span("decoder.input", || {
            let tokens: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
            let frames = encoded.cross_k.shape().get(1).copied().unwrap_or(0);
            let mask: Vec<F16> = (0..frames)
                .map(|i| F16::from_f32(if i < encoded.valid { 0.0 } else { ATTN_MASK }))
                .collect();
            Ok::<_, CohereError>((
                MultiArray::from_slice(&tokens, &[1, prompt.len()])?,
                MultiArray::from_slice(&mask, &[1, 1, 1, frames])?,
            ))
        })?;
        let inputs = [
            ("tokens", &tokens),
            ("cross_k", &encoded.cross_k),
            ("cross_v", &encoded.cross_v),
            ("cross_mask", &mask),
        ];
        let out = self
            .stats
            .decoder_call(|| span("decoder.prompt", || model.predict(&inputs)))?;
        span("decoder.output", || {
            self.state.copy_region_from("k_cache", &out.get("k")?)?;
            self.state.copy_region_from("v_cache", &out.get("v")?)?;
            out.get("logits")?.read_f32_into(&mut self.logits)
        })?;
        Ok(true)
    }

    /// Encodes `samples` of silence in the bucket that holds them (the largest if none
    /// does) and runs the prompt block (if the package has one) and one decoder step on
    /// `prompt`'s first token.
    pub(super) fn prepare(&mut self, samples: usize, prompt: &[u32]) -> Result<(), CohereError> {
        let largest = self.buckets.last().map_or(1, |b| b.samples);
        self.encode(&vec![0.0; samples.clamp(1, largest)])?;
        self.prompt(prompt)?;
        self.step(prompt.first().copied().unwrap_or(0), 0)
    }

    /// Greedy decoding of one chunk: the prompt from offset 0 (in one call with a prompt
    /// block, else token by token), then the best token (the first on ties) until
    /// end-of-text or the last decoder position.
    pub(super) fn chunk(
        &mut self,
        samples: &[f32],
        prompt: &[u32],
    ) -> Result<ChunkOutput, CohereError> {
        self.stats = Stats {
            windows: 1,
            ..Stats::default()
        };
        self.encode(samples)?;
        let start = Instant::now();
        if !self.prompt(prompt)? {
            for (offset, &token) in prompt.iter().enumerate() {
                self.step(token, offset)?;
            }
        }
        let mut tokens = Vec::new();
        let mut offset = prompt.len();
        loop {
            let token = span("decoder.sample", || argmax(&self.logits) as u32);
            if token == self.config.eos {
                break;
            }
            tokens.push(token);
            if offset >= self.config.dims.dec_positions {
                break;
            }
            self.step(token, offset)?;
            offset += 1;
        }
        self.stats.decode += start.elapsed();
        self.step_times.record(&self.stats);
        Ok(ChunkOutput {
            tokens,
            stats: self.stats,
        })
    }
}
