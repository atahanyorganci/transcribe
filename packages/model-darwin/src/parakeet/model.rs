//! The Core ML side of [`super::Parakeet`]: the package's three models.
//!
//! - `frontend` (CPU, float32), one function per audio length (`audio_<samples>`):
//!   `(audio [n], length [1]) -> (mel [1, n_mels, n / 160 + 1], mel_length [1])`;
//! - `encoder` (Neural Engine, float16), the same functions:
//!   `(mel, mel_length) -> (enc [1, frames, joint_hidden] f32, enc_length [1])`;
//! - `decoder`: one greedy TDT step, `(enc [1, joint_hidden], label [1], h, c) -> (logits
//!   [1, vocab_size + 1 + num_durations] f16, h_out, c_out)`: the host picks the best token
//!   (blank included) and the best duration, and runs the loop. Packages of Core ML
//!   version 1 return the best token and duration (frames) instead, `(token [1] i32,
//!   duration [1] i32, h_out, c_out)`.
//!
//! `transcribe_models.parakeet.Parakeet` (Python) is its twin (decoding in
//! `transcribe_models.decode.parakeet`).

use std::time::{Duration, Instant};

use transcribe_coreml::{DataType, Model as CoreMlModel, MultiArray};

use super::{ChunkOutput, Config, ParakeetError, ParakeetOptions};
use crate::{
    Stats,
    common::EncoderTimes,
    package::Package,
    profile::{guard, span},
};

/// Version of the Core ML models' signatures the exporter writes (`coreml_version`).
pub const COREML_VERSION: u32 = 2;
/// Versions this crate runs: 1 (the decoder chooses the token and duration) and 2 (it
/// returns logits, decision `REC-0028`).
pub const COREML_VERSIONS: &[u32] = &[1, COREML_VERSION];

pub(super) fn function_name(samples: usize) -> String {
    format!("audio_{samples}")
}

/// One audio bucket: its length (samples) and models.
struct Bucket {
    samples: usize,
    frontend: CoreMlModel,
    encoder: CoreMlModel,
}

pub(super) struct Model {
    config: Config,
    buckets: Vec<Bucket>,
    decoder: CoreMlModel,
    /// Fastest encoder time per bucket (samples).
    encoder_times: EncoderTimes,
}

impl Model {
    pub(super) fn load(
        package: &Package,
        config: Config,
        options: &ParakeetOptions,
    ) -> Result<Self, ParakeetError> {
        if !COREML_VERSIONS.contains(&config.coreml_version) {
            return Err(ParakeetError::Unsupported(format!(
                "Core ML version {} (this crate runs {COREML_VERSIONS:?}); re-export the model",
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
                    encoder: package.load_model("encoder", function, units)?,
                })
            })
            .collect::<Result<Vec<_>, ParakeetError>>()?;
        let mut model = Self {
            decoder: package.load_model("decoder", None, units)?,
            buckets,
            config,
            encoder_times: EncoderTimes::default(),
        };
        if options.warmup {
            // The first prediction of a model sets it up on its device.
            for k in 0..model.buckets.len() {
                model.chunk(&vec![0.0; model.buckets[k].samples])?;
            }
            // First predictions are slow: they don't predict encoder times.
            model.encoder_times = EncoderTimes::default();
        }
        Ok(model)
    }

    /// Encodes `samples` (at most the largest bucket), zero-padded to the shortest bucket
    /// that holds them; returns the encoder output rows (`[frames, joint_hidden]`, row-major)
    /// and the valid frame count, and adds the front end's and encoder's times to `stats`.
    fn encode(
        &mut self,
        samples: &[f32],
        stats: &mut Stats,
    ) -> Result<(Vec<f32>, usize), ParakeetError> {
        let start = Instant::now();
        let bucket = &self.buckets[self.bucket(samples.len())?];
        let (audio, length) = span("frontend.input", || {
            let mut padded = vec![0f32; bucket.samples];
            padded[..samples.len()].copy_from_slice(samples);
            Ok::<_, ParakeetError>((
                MultiArray::from_slice(&padded, &[bucket.samples])?,
                MultiArray::from_slice(&[samples.len() as i32], &[1])?,
            ))
        })?;
        let features = span("frontend.predict", || {
            bucket
                .frontend
                .predict(&[("audio", &audio), ("length", &length)])
        })?;
        let (mel, mel_length) = span("frontend.output", || {
            Ok::<_, ParakeetError>((features.get("mel")?, features.get("mel_length")?))
        })?;
        stats.frontend += start.elapsed();
        let start = Instant::now();
        let out = span("encoder.predict", || {
            bucket
                .encoder
                .predict(&[("mel", &mel), ("mel_length", &mel_length)])
        })?;
        let (frames, enc) = span("encoder.output", || {
            Ok::<_, ParakeetError>((
                out.get("enc_length")?.to_vec::<i32>()?[0].max(0) as usize,
                out.get("enc")?.to_f32()?,
            ))
        })?;
        let samples = bucket.samples;
        self.encoder_times.record(samples, start.elapsed());
        stats.encode += start.elapsed();
        Ok((enc, frames))
    }

    /// Index of the shortest bucket that holds `samples`.
    fn bucket(&self, samples: usize) -> Result<usize, ParakeetError> {
        self.buckets
            .iter()
            .position(|b| b.samples >= samples)
            .ok_or_else(|| {
                ParakeetError::Unsupported("chunk longer than the largest bucket".into())
            })
    }

    /// When a [`crate::common::Boost`] should start before encoding `samples`.
    pub(super) fn boost_delay(&self, samples: usize) -> Duration {
        self.bucket(samples).map_or(Duration::ZERO, |k| {
            self.encoder_times.delay(self.buckets[k].samples)
        })
    }

    /// Runs the front end and encoder of the bucket that holds `samples` on silence, and one
    /// decoder step.
    pub(super) fn prepare(&mut self, samples: usize) -> Result<(), ParakeetError> {
        let largest = self.buckets.last().map_or(1, |b| b.samples);
        let mut stats = Stats::default();
        let (enc, _) = self.encode(&vec![0.0; samples.clamp(1, largest)], &mut stats)?;
        self.decode(&enc, 1, &mut stats)?;
        Ok(())
    }

    /// Encodes and decodes one chunk.
    pub(super) fn chunk(&mut self, samples: &[f32]) -> Result<ChunkOutput, ParakeetError> {
        let mut stats = Stats {
            windows: 1,
            ..Stats::default()
        };
        let (enc, frames) = self.encode(samples, &mut stats)?;
        let start = Instant::now();
        let tokens = self.decode(&enc, frames, &mut stats)?;
        stats.decode += start.elapsed();
        Ok(ChunkOutput { tokens, stats })
    }

    /// Greedy TDT decoding of one chunk, one decoder call per step: NeMo's label looping
    /// (batch 1), as `packages/model-darwin/docs/spec/parakeet-decoding.md` specifies.
    fn decode(
        &self,
        enc: &[f32],
        frames: usize,
        stats: &mut Stats,
    ) -> Result<Vec<(u32, u32, u32)>, ParakeetError> {
        let d = &self.config.dims;
        let hidden = d.joint_hidden;
        let blank = self.config.blank as i32;
        let state = [d.pred_layers, 1, d.pred_hidden];
        // The state before and after a step; the step writes into the second pair, which
        // becomes the first when it emits a token. Core ML writes the outputs into these
        // arrays instead of allocating its own (`predict_into`).
        let [h, c, h_next, c_next] = [(); 4].map(|_| MultiArray::zeros(&state, DataType::Float32));
        let (mut h, mut c, mut h_next, mut c_next) = (h?, c?, h_next?, c_next?);
        let frame = MultiArray::from_slice(&vec![0f32; hidden], &[1, hidden])?;
        let label = MultiArray::from_slice(&[blank], &[1])?;
        let durations = &self.config.durations;
        let tokens_end = blank as usize + 1;
        // Version 2 returns logits; version 1 the token and duration.
        let logits = self.config.coreml_version >= 2;
        let choice = if logits {
            (
                "logits",
                MultiArray::zeros(&[1, tokens_end + d.num_durations], DataType::Float16)?,
            )
        } else {
            ("token", MultiArray::zeros(&[1], DataType::Int32)?)
        };
        let duration_out = MultiArray::zeros(&[1], DataType::Int32)?;
        let mut scores = Vec::new();
        let (mut t, mut count, mut last_t) = (0usize, 0u32, None::<usize>);
        let mut tokens = Vec::new();
        while t < frames {
            span("decoder.input", || {
                frame.write(&enc[t * hidden..(t + 1) * hidden])
            })?;
            let mut outputs = vec![
                (choice.0, &choice.1),
                ("h_out", &h_next),
                ("c_out", &c_next),
            ];
            if !logits {
                outputs.push(("duration", &duration_out));
            }
            stats.decoder_call(|| {
                span("decoder.predict", || {
                    self.decoder.predict_into(
                        &[("enc", &frame), ("label", &label), ("h", &h), ("c", &c)],
                        &outputs,
                    )
                })
            })?;
            let _output = guard("decoder.output");
            let (token, mut duration) = if logits {
                choice.1.read_f32_into(&mut scores)?;
                let duration = durations.get(argmax(&scores[tokens_end..])).copied();
                (
                    argmax(&scores[..tokens_end]) as i32,
                    duration.unwrap_or(0) as usize,
                )
            } else {
                (
                    choice.1.to_vec::<i32>()?[0],
                    duration_out.to_vec::<i32>()?[0].max(0) as usize,
                )
            };
            if token == blank && duration == 0 {
                duration = 1;
            }
            let t_label = t;
            t += duration;
            if token != blank {
                count = if last_t == Some(t_label) {
                    count + 1
                } else {
                    1
                };
                last_t = Some(t_label);
                if count >= self.config.max_symbols && t == t_label && t < frames {
                    t += 1;
                }
                label.write(&[token])?;
                std::mem::swap(&mut h, &mut h_next);
                std::mem::swap(&mut c, &mut c_next);
                tokens.push((token as u32, t_label as u32, duration as u32));
            }
        }
        Ok(tokens)
    }
}

/// Index of the first highest value.
fn argmax(values: &[f32]) -> usize {
    let mut best = 0;
    for (i, &v) in values.iter().enumerate() {
        if v > values[best] {
            best = i;
        }
    }
    best
}
