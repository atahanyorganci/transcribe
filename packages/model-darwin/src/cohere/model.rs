//! The Core ML side of [`super::Cohere`]: the package's models.
//!
//! - `frontend` (CPU, float32), one function per audio bucket (`audio_<samples>`):
//!   `(audio [n], length [1]) -> (mel [1, n_mels, n / 160 + 1], mel_length [1])`;
//! - `encoder_0` … `encoder_<k - 1>` (Neural Engine), the same functions: the FastConformer
//!   in segments of layers. The first takes `(mel, mel_length)`, later ones `(hidden,
//!   mel_length)`; the last returns `(cross_k, cross_v [dec_layers, frames, dec_model])`, the
//!   others `hidden_out`;
//! - `decoder` (Neural Engine), stateful, one token per call: `(token [1, 1], offset [1],
//!   cross_mask [1, 1, 1, max_frames]) -> logits [1, vocab]`.
//!
//! `transcribe_models.cohere.Cohere` (Python) is its twin (decoding in
//! `transcribe_models.decode.cohere`).

use std::time::Instant;

use transcribe_coreml::{F16, Model as CoreMlModel, MultiArray, State};

use super::{CohereError, CohereOptions, Config};
use crate::{
    Stats,
    common::EncoderTimes,
    package::Package,
    profile::{guard, span},
};

/// Version of the Core ML models' signatures this crate runs (`coreml_version`).
pub const COREML_VERSION: u32 = 1;
/// Added to the cross-attention scores of frames past the chunk.
const ATTN_MASK: f32 = -10_000.0;

pub(super) fn function_name(samples: usize) -> String {
    format!("audio_{samples}")
}

/// One audio bucket: its length (samples) and models.
struct Bucket {
    samples: usize,
    frontend: CoreMlModel,
    encoders: Vec<CoreMlModel>,
}

/// Tokens and timings of one chunk.
pub(super) struct ChunkOutput {
    pub tokens: Vec<u32>,
    pub stats: Stats,
}

pub(super) struct Model {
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
    /// The last step's logits.
    logits: Vec<f32>,
}

impl Model {
    pub(super) fn load(
        package: &Package,
        config: Config,
        options: &CohereOptions,
    ) -> Result<Self, CohereError> {
        if config.coreml_version != COREML_VERSION {
            return Err(CohereError::Unsupported(format!(
                "Core ML version {} (this crate runs {COREML_VERSION}); re-export the model",
                config.coreml_version
            )));
        }
        let units = options.compute_units;
        let buckets = config
            .audio_buckets
            .iter()
            .map(|&samples| {
                let function = Some(function_name(samples));
                Ok(Bucket {
                    samples,
                    frontend: package.load_model("frontend", function.clone(), units)?,
                    encoders: (0..config.encoder_segments)
                        .map(|k| {
                            package.load_model(&format!("encoder_{k}"), function.clone(), units)
                        })
                        .collect::<Result<_, _>>()?,
                })
            })
            .collect::<Result<Vec<_>, CohereError>>()?;
        let decoder = package.load_model("decoder", None, units)?;
        let state = decoder.new_state();
        let frames = config.max_frames;
        let mut model = Self {
            token: MultiArray::from_slice(&[0i32], &[1, 1])?,
            offset: MultiArray::from_slice(&[0i32], &[1])?,
            mask: MultiArray::from_slice(&vec![F16::from_f32(0.0); frames], &[1, 1, 1, frames])?,
            buckets,
            decoder,
            state,
            config,
            stats: Stats::default(),
            encoder_times: EncoderTimes::default(),
            logits: Vec::new(),
        };
        if options.warmup {
            // The first prediction of each model sets it up on its device.
            let first = model
                .config
                .prompts
                .values()
                .next()
                .and_then(|p| p.first().copied());
            for k in 0..model.buckets.len() {
                model.encode(&vec![0.0; model.buckets[k].samples])?;
                model.step(first.unwrap_or(0), 0)?;
            }
            // First predictions are slow: they don't predict encoder times.
            model.encoder_times = EncoderTimes::default();
        }
        Ok(model)
    }

    /// Encodes one chunk (at most the largest bucket), zero-padded to the shortest bucket
    /// that holds it, and writes its cross-attention keys and values into the decoder's
    /// state; the mask lets the decoder attend to the chunk's valid frames only.
    fn encode(&mut self, samples: &[f32]) -> Result<(), CohereError> {
        let bucket = &self.buckets[self.bucket(samples.len())?];
        let start = Instant::now();
        let (audio, length) = span("frontend.input", || {
            let mut padded = vec![0f32; bucket.samples];
            padded[..samples.len()].copy_from_slice(samples);
            Ok::<_, CohereError>((
                MultiArray::from_slice(&padded, &[bucket.samples])?,
                MultiArray::from_slice(&[samples.len() as i32], &[1])?,
            ))
        })?;
        let features = span("frontend.predict", || {
            bucket
                .frontend
                .predict(&[("audio", &audio), ("length", &length)])
        })?;
        let (mut hidden, mel_length) = span("frontend.output", || {
            Ok::<_, CohereError>((features.get("mel")?, features.get("mel_length")?))
        })?;
        self.stats.frontend += start.elapsed();
        let start = Instant::now();
        let last = bucket.encoders.len() - 1;
        const SEGMENTS: [&str; 4] = [
            "encoder.predict.0",
            "encoder.predict.1",
            "encoder.predict.2",
            "encoder.predict.3",
        ];
        for (k, segment) in bucket.encoders.iter().enumerate() {
            let input = if k == 0 { "mel" } else { "hidden" };
            let out = span(SEGMENTS[k.min(3)], || {
                segment.predict(&[(input, &hidden), ("mel_length", &mel_length)])
            })?;
            if k < last {
                hidden = span("encoder.output", || out.get("hidden_out"))?;
            } else {
                let _handover = guard("encoder.handover");
                self.state
                    .copy_region_from("cross_k", &out.get("cross_k")?)?;
                self.state
                    .copy_region_from("cross_v", &out.get("cross_v")?)?;
            }
        }
        let valid = self.config.valid_frames(samples.len());
        let mask: Vec<F16> = (0..self.config.max_frames)
            .map(|i| F16::from_f32(if i < valid { 0.0 } else { ATTN_MASK }))
            .collect();
        self.mask.write(&mask)?;
        let samples = bucket.samples;
        self.encoder_times.record(samples, start.elapsed());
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

    /// Encodes `samples` of silence in the bucket that holds them (the largest if none
    /// does) and runs one decoder step on `token`.
    pub(super) fn prepare(&mut self, samples: usize, token: u32) -> Result<(), CohereError> {
        let largest = self.buckets.last().map_or(1, |b| b.samples);
        self.encode(&vec![0.0; samples.clamp(1, largest)])?;
        self.step(token, 0)
    }

    /// Greedy decoding of one chunk: the prompt token by token from offset 0, then the best
    /// token (the first on ties) until end-of-text or the last decoder position.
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
        for (offset, &token) in prompt.iter().enumerate() {
            self.step(token, offset)?;
        }
        let mut tokens = Vec::new();
        let mut offset = prompt.len();
        loop {
            let token = span("decoder.sample", || argmax(&self.logits));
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
        Ok(ChunkOutput {
            tokens,
            stats: self.stats,
        })
    }
}

/// Index of the largest value, the first on ties.
fn argmax(values: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &v) in values.iter().enumerate() {
        if v > values[best] {
            best = i;
        }
    }
    best as u32
}
