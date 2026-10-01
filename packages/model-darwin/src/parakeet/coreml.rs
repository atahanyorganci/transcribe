//! The Core ML side of [`super::Parakeet`]: packages exported by `transcribe-export parakeet
//! --coreml` (`transcribe_model_mlx.coreml.parakeet`), with three models:
//!
//! - `frontend` (CPU, float32), one function per audio bucket (`audio_<samples>`):
//!   `(audio [n], length [1]) -> (mel [1, n_mels, n / 160 + 1], mel_length [1])`;
//! - `encoder` (Neural Engine, float16), the same functions:
//!   `(mel, mel_length) -> (enc [1, frames, joint_hidden] f32, enc_length [1])`;
//! - `decoder`: one greedy TDT step, `(enc [1, joint_hidden], label [1], h, c) -> (token
//!   [1], duration [1], h_out, c_out)`; the host runs the loop.
//!
//! Decoding follows the same rules as the MLX decoder graph (one step per call instead of
//! [`super::Config::decode_steps`]); `transcribe_model_mlx.coreml.parakeet.Parakeet`
//! (Python) is its twin.

use std::time::Instant;

use transcribe_coreml::{ComputeUnits, Model, ModelOptions, MultiArray};

use super::{ChunkOutput, Config, ParakeetError, ParakeetOptions};
use crate::package::Package;

/// Version of the Core ML models' signatures this crate runs (`coreml_version`).
pub const COREML_VERSION: u32 = 1;

pub(super) fn function_name(samples: usize) -> String {
    format!("audio_{samples}")
}

/// Loads model `name` of `package` (function `function`), on `units` or the package's
/// compute units.
pub(crate) fn load_model(
    package: &Package,
    name: &str,
    function: Option<String>,
    units: Option<ComputeUnits>,
) -> Result<Model, crate::PackageError> {
    let (entry, path) = package.coreml_model(name)?;
    let compute_units = units
        .or_else(|| ComputeUnits::parse(&entry.compute_units))
        .unwrap_or_default();
    Ok(Model::load(
        path,
        &ModelOptions {
            compute_units,
            function,
        },
    )?)
}

/// One audio bucket: its length (samples) and models.
struct Bucket {
    samples: usize,
    frontend: Model,
    encoder: Model,
}

pub(super) struct CoreMlModel {
    config: Config,
    buckets: Vec<Bucket>,
    decoder: Model,
}

impl CoreMlModel {
    pub(super) fn load(
        package: &Package,
        config: Config,
        options: &ParakeetOptions,
    ) -> Result<Self, ParakeetError> {
        if config.coreml_version != COREML_VERSION {
            return Err(ParakeetError::Unsupported(format!(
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
                    frontend: load_model(package, "frontend", function.clone(), units)?,
                    encoder: load_model(package, "encoder", function, units)?,
                })
            })
            .collect::<Result<Vec<_>, ParakeetError>>()?;
        let model = Self {
            decoder: load_model(package, "decoder", None, units)?,
            buckets,
            config,
        };
        if options.warmup {
            // The first prediction of a model sets it up on its device.
            for bucket in &model.buckets {
                model.chunk(&vec![0.0; bucket.samples])?;
            }
        }
        Ok(model)
    }

    /// Encodes `samples` (at most the largest bucket), zero-padded to the shortest bucket
    /// that holds them; returns the encoder output rows (`[frames, joint_hidden]`, row-major)
    /// and the valid frame count.
    fn encode(&self, samples: &[f32]) -> Result<(Vec<f32>, usize), ParakeetError> {
        let bucket = self
            .buckets
            .iter()
            .find(|b| b.samples >= samples.len())
            .ok_or_else(|| {
                ParakeetError::Unsupported("chunk longer than the largest bucket".into())
            })?;
        let mut padded = vec![0f32; bucket.samples];
        padded[..samples.len()].copy_from_slice(samples);
        let audio = MultiArray::from_slice(&padded, &[bucket.samples])?;
        let length = MultiArray::from_slice(&[samples.len() as i32], &[1])?;
        let features = bucket
            .frontend
            .predict(&[("audio", &audio), ("length", &length)])?;
        let (mel, mel_length) = (features.get("mel")?, features.get("mel_length")?);
        let out = bucket
            .encoder
            .predict(&[("mel", &mel), ("mel_length", &mel_length)])?;
        let frames = out.get("enc_length")?.to_vec::<i32>()?[0].max(0) as usize;
        Ok((out.get("enc")?.to_f32()?, frames))
    }

    /// Encodes and decodes one chunk.
    pub(super) fn chunk(&self, samples: &[f32]) -> Result<ChunkOutput, ParakeetError> {
        let start = Instant::now();
        let (enc, frames) = self.encode(samples)?;
        let encode = start.elapsed();
        let start = Instant::now();
        let tokens = self.decode(&enc, frames)?;
        Ok(ChunkOutput {
            tokens,
            encode,
            decode: start.elapsed(),
            encoder_peak: 0,
            decoder_peak: 0,
        })
    }

    /// Greedy TDT decoding of one chunk, one decoder call per step: the rules of the MLX
    /// decoder graph (`models.parakeet.decode_steps`).
    fn decode(&self, enc: &[f32], frames: usize) -> Result<Vec<(u32, u32, u32)>, ParakeetError> {
        let d = &self.config.dims;
        let hidden = d.joint_hidden;
        let blank = self.config.blank as i32;
        let state = [d.pred_layers, 1, d.pred_hidden];
        let zeros = vec![0f32; state.iter().product()];
        let mut h = MultiArray::from_slice(&zeros, &state)?;
        let mut c = MultiArray::from_slice(&zeros, &state)?;
        let frame = MultiArray::from_slice(&vec![0f32; hidden], &[1, hidden])?;
        let label = MultiArray::from_slice(&[blank], &[1])?;
        let (mut t, mut count, mut last_t) = (0usize, 0u32, None::<usize>);
        let mut tokens = Vec::new();
        while t < frames {
            frame.write(&enc[t * hidden..(t + 1) * hidden])?;
            let out = self.decoder.predict(&[
                ("enc", &frame),
                ("label", &label),
                ("h", &h),
                ("c", &c),
            ])?;
            let token = out.get("token")?.to_vec::<i32>()?[0];
            let mut duration = out.get("duration")?.to_vec::<i32>()?[0].max(0) as usize;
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
                h = out.get("h_out")?;
                c = out.get("c_out")?;
                tokens.push((token as u32, t_label as u32, duration as u32));
            }
        }
        Ok(tokens)
    }
}
