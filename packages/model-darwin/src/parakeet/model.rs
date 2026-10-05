//! The Core ML side of [`super::Parakeet`]: the package's three models.
//!
//! - `frontend` (CPU, float32), one function per audio length (`audio_<samples>`):
//!   `(audio [n], length [1]) -> (mel [1, n_mels, n / 160 + 1], mel_length [1])`;
//! - `encoder` (Neural Engine, float16), the same functions:
//!   `(mel, mel_length) -> (enc [1, frames, joint_hidden] f32, enc_length [1])`;
//! - the decoder step, natively from `weights.decoder` (version 3, int8, decision
//!   `REC-0030`, [`crate::native_decoder`]): the prediction network on the last label and
//!   the joint on one encoder frame; the host picks the best token (blank included) and the
//!   best duration and runs the loop. Versions 1 and 2 have a Core ML `decoder`, `(enc [1,
//!   joint_hidden], label [1], h, c) -> (logits [1, vocab_size + 1 + num_durations] f16,
//!   h_out, c_out)`; version 1 returns the best token and duration (frames) instead,
//!   `(token [1] i32, duration [1] i32, h_out, c_out)`.
//!
//! `transcribe_models.parakeet.Parakeet` (Python) is its twin (decoding in
//! `transcribe_models.decode.parakeet`).

use std::time::{Duration, Instant};

use transcribe_coreml::{ComputeUnits, DataType, Model as CoreMlModel, MultiArray};

use super::{ChunkOutput, Config, ParakeetError, ParakeetOptions};
use crate::{
    Stats,
    common::{EncoderTimes, OnDemand, Residency, argmax, lengths_on_demand},
    native_decoder::{self, NativeDecoder, Scratch},
    package::Package,
    profile::{guard, span},
};

/// Version of the Core ML models' signatures the exporter writes (`coreml_version`).
pub const COREML_VERSION: u32 = 3;
/// Versions this crate runs: 1 (a Core ML decoder chooses the token and duration), 2 (it
/// returns logits, decision `REC-0028`) and 3 (the decoder step runs natively from int8
/// weights, decision `REC-0030`).
pub const COREML_VERSIONS: &[u32] = &[1, 2, COREML_VERSION];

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
    encoder: CoreMlModel,
}

impl BucketModels {
    fn load(
        package: &Package,
        samples: usize,
        units: Option<ComputeUnits>,
    ) -> Result<Self, ParakeetError> {
        span("encoder.load", || {
            let function = Some(function_name(samples));
            Ok(Self {
                frontend: package.load_model("frontend", function.clone(), units)?,
                encoder: package.load_model("encoder", function, units)?,
            })
        })
    }
}

/// The decoder step: Core ML's (versions 1 and 2) or native (version 3).
enum Decoder {
    CoreMl(CoreMlModel),
    Native(Box<NativeDecoder>),
}

pub(super) struct Model {
    package: Box<Package>,
    units: Option<ComputeUnits>,
    /// Which input lengths stay loaded (decision `DARWIN-0005`).
    residency: Residency,
    config: Config,
    buckets: Vec<Bucket>,
    decoder: Decoder,
    /// Fastest encoder time per bucket (samples).
    encoder_times: EncoderTimes,
    /// The front end's length input.
    length: MultiArray,
    /// The last chunk's encoder output rows (`[frames, joint_hidden]`).
    enc: Vec<f32>,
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
                Ok(Bucket {
                    samples,
                    models: OnDemand::default(),
                    audio: MultiArray::zeros(&[samples], DataType::Float32)?,
                })
            })
            .collect::<Result<Vec<_>, ParakeetError>>()?;
        let decoder = if config.coreml_version >= 3 {
            let native =
                NativeDecoder::from_bytes(&package.weights("decoder", native_decoder::KIND)?)?;
            let d = &config.dims;
            let labels = config.blank as usize + 1;
            if native.outputs() != labels + d.num_durations
                || native.joint_hidden() != d.joint_hidden
                || native.labels() != labels
            {
                return Err(ParakeetError::Unsupported(
                    "the decoder weights don't match the config's dimensions".into(),
                ));
            }
            Decoder::Native(Box::new(native))
        } else {
            Decoder::CoreMl(package.load_model("decoder", None, units)?)
        };
        // Lengths a model drops load again from Core ML's compile cache, if the package's
        // Neural Engine functions fit it; otherwise every length stays loaded.
        let residency = if lengths_on_demand(package) {
            Residency::new(options.loaded_lengths)
        } else {
            Residency::unlimited()
        };
        let mut model = Self {
            decoder,
            package: Box::new(package.clone()),
            units,
            residency,
            buckets,
            config,
            encoder_times: EncoderTimes::default(),
            length: MultiArray::zeros(&[1], DataType::Int32)?,
            enc: Vec::new(),
        };
        if options.warmup {
            // Every length once, longest first: Core ML compiles a function on its first
            // load and sets it up on its first prediction; the residency then keeps the
            // shortest (DARWIN-0004, DARWIN-0005), and a chunk or `prepare` loads another.
            for k in (0..model.buckets.len()).rev() {
                model.chunk(&vec![0.0; model.buckets[k].samples])?;
            }
            // First predictions are slow: they don't predict encoder times.
            model.encoder_times = EncoderTimes::default();
        }
        Ok(model)
    }

    /// Encodes `samples` (at most the largest bucket), zero-padded to the shortest bucket
    /// that holds them, into [`Model::enc`] (`[frames, joint_hidden]`, row-major); returns
    /// the valid frame count, and adds the front end's and encoder's times to `stats`.
    fn encode(&mut self, samples: &[f32], stats: &mut Stats) -> Result<usize, ParakeetError> {
        let k = self.bucket(samples.len())?;
        for evicted in self.residency.touch(k) {
            self.buckets[evicted].models.unload();
        }
        let (package, units) = (&self.package, self.units);
        let bucket = &mut self.buckets[k];
        let bucket_samples = bucket.samples;
        let models = bucket
            .models
            .load(|| BucketModels::load(package, bucket_samples, units))?;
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
        let (mel, mel_length) = span("frontend.output", || {
            Ok::<_, ParakeetError>((features.get("mel")?, features.get("mel_length")?))
        })?;
        stats.frontend += start.elapsed();
        let start = Instant::now();
        let out = span("encoder.predict", || {
            models
                .encoder
                .predict(&[("mel", &mel), ("mel_length", &mel_length)])
        })?;
        let enc = &mut self.enc;
        let frames = span("encoder.output", || {
            out.get("enc")?.read_f32_into(enc)?;
            Ok::<_, ParakeetError>(out.get("enc_length")?.to_vec::<i32>()?[0].max(0) as usize)
        })?;
        self.encoder_times.record(bucket_samples, start.elapsed());
        stats.encode += start.elapsed();
        Ok(frames)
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
        self.encode(&vec![0.0; samples.clamp(1, largest)], &mut stats)?;
        self.decode(&self.enc, 1, &mut stats)?;
        Ok(())
    }

    /// Encodes and decodes one chunk.
    pub(super) fn chunk(&mut self, samples: &[f32]) -> Result<ChunkOutput, ParakeetError> {
        let mut stats = Stats {
            windows: 1,
            ..Stats::default()
        };
        let frames = self.encode(samples, &mut stats)?;
        let start = Instant::now();
        let tokens = self.decode(&self.enc, frames, &mut stats)?;
        stats.decode += start.elapsed();
        Ok(ChunkOutput { tokens, stats })
    }

    /// Greedy TDT decoding of one chunk: NeMo's label looping (batch 1), as
    /// `packages/model-darwin/docs/spec/parakeet-decoding.md` specifies.
    fn decode(
        &self,
        enc: &[f32],
        frames: usize,
        stats: &mut Stats,
    ) -> Result<Vec<(u32, u32, u32)>, ParakeetError> {
        match &self.decoder {
            Decoder::CoreMl(decoder) => self.decode_coreml(decoder, enc, frames, stats),
            Decoder::Native(decoder) => Ok(self.decode_native(decoder, enc, frames, stats)),
        }
    }

    /// [`Model::decode`] with the native step: the joint once per step (a decoder call in
    /// `stats`), the prediction network once per emitted token (a blank leaves its input,
    /// so its output, unchanged; its time counts as decoder time).
    fn decode_native(
        &self,
        decoder: &NativeDecoder,
        enc: &[f32],
        frames: usize,
        stats: &mut Stats,
    ) -> Vec<(u32, u32, u32)> {
        let hidden = self.config.dims.joint_hidden;
        let blank = self.config.blank as usize;
        let tokens_end = blank + 1;
        let durations = &self.config.durations;
        let (mut joint_scratch, mut predict_scratch) = (Scratch::default(), Scratch::default());
        // The state before the last label and after it; the second becomes the first when
        // a token is emitted.
        let (mut state, mut next) = (decoder.state(), decoder.state());
        let mut g = vec![0f32; hidden];
        let mut logits = vec![0f32; decoder.outputs()];
        let mut predict = |label, state: &_, next: &mut _, g: &mut [f32], stats: &mut Stats| {
            let start = Instant::now();
            span("decoder.predict", || {
                decoder.predict(label, state, next, g, &mut predict_scratch)
            });
            stats.decoder += start.elapsed();
        };
        predict(blank, &state, &mut next, &mut g, stats);
        let (mut t, mut count, mut last_t) = (0usize, 0u32, None::<usize>);
        let mut tokens = Vec::new();
        while t < frames {
            let frame = &enc[t * hidden..(t + 1) * hidden];
            stats.decoder_call(|| {
                span("decoder.joint", || {
                    decoder.joint(frame, &g, &mut logits, &mut joint_scratch)
                })
            });
            let (token, duration) = span("decoder.output", || {
                let duration = durations.get(argmax(&logits[tokens_end..])).copied();
                (
                    argmax(&logits[..tokens_end]),
                    duration.unwrap_or(0) as usize,
                )
            });
            let mut duration = duration;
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
                std::mem::swap(&mut state, &mut next);
                predict(token, &state, &mut next, &mut g, stats);
                tokens.push((token as u32, t_label as u32, duration as u32));
            }
        }
        tokens
    }

    /// [`Model::decode`] with a Core ML decoder (versions 1 and 2), one call per step.
    fn decode_coreml(
        &self,
        decoder: &CoreMlModel,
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
                    decoder.predict_into(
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
