//! The Core ML side of [`super::Nemotron`]: the package's three models.
//!
//! - `frontend` (CPU, float32), one function per window size (`window_<N>`):
//!   `(audio [160 (F - 1) + 513], end [1], mel_valid [1]) -> mel [1, n_mels, F]`, F = 8 N + 9;
//! - `encoder` (Neural Engine, float16), the same functions: `(mel, lead [1], mel_valid [1],
//!   prompt [1, num_prompts], attn_cache, conv_cache) -> (enc [1, N, joint_hidden] f32,
//!   attn_cache_out, conv_cache_out)`: one window of the cache-aware encoder, the caches
//!   carried to the next window;
//! - `decoder`: the prediction network on the last label and the joint over a block of
//!   frames, `(enc [K, joint_hidden], label [1], h, c) -> (tokens [K], h_out, c_out)`, K =
//!   `decoder_frames`; the host runs the loop.
//!
//! `transcribe_models.nemotron.Nemotron` (Python) is its twin (decoding in
//! `transcribe_models.decode.nemotron`).

use std::time::{Duration, Instant};

use transcribe_coreml::{DataType, Model as CoreMlModel, MultiArray};

use super::{Config, NemotronError, NemotronOptions, Window};
use crate::package::Package;

/// Version of the Core ML models' signatures this crate runs (`coreml_version`).
pub const COREML_VERSION: u32 = 1;

pub(super) fn function_name(size: usize) -> String {
    format!("window_{size}")
}

/// One window size: its encoder frames and models.
struct Size {
    size: usize,
    frontend: CoreMlModel,
    encoder: CoreMlModel,
}

/// The greedy loop's state, carried from window to window: the frames seen so far, the
/// current frame, the last emitted label and the prediction network's state, and the
/// emissions at the last emission frame.
struct Loop {
    frames: usize,
    t: usize,
    count: u32,
    last_t: Option<usize>,
    label: MultiArray,
    h: MultiArray,
    c: MultiArray,
}

/// Tokens (`(id, frame)`, frames from the start of the audio) and timings of one
/// transcription.
pub(super) struct Output {
    pub tokens: Vec<(u32, u32)>,
    pub windows: usize,
    pub encode: Duration,
    pub decode: Duration,
}

pub(super) struct Model {
    config: Config,
    sizes: Vec<Size>,
    decoder: CoreMlModel,
}

impl Model {
    pub(super) fn load(
        package: &Package,
        config: Config,
        options: &NemotronOptions,
    ) -> Result<Self, NemotronError> {
        if config.coreml_version != COREML_VERSION {
            return Err(NemotronError::Unsupported(format!(
                "Core ML version {} (this crate runs {COREML_VERSION}); re-export the model",
                config.coreml_version
            )));
        }
        let units = options.compute_units;
        let sizes = config
            .windows
            .iter()
            .map(|&size| {
                let function = Some(function_name(size));
                Ok(Size {
                    size,
                    frontend: package.load_model("frontend", function.clone(), units)?,
                    encoder: package.load_model("encoder", function, units)?,
                })
            })
            .collect::<Result<Vec<_>, NemotronError>>()?;
        let model = Self {
            decoder: package.load_model("decoder", None, units)?,
            sizes,
            config,
        };
        if options.warmup {
            // The first prediction of a model sets it up on its device: one window of each
            // size (a window of N frames is at most 8 N mel frames of audio).
            let prompt = model.prompt(None)?;
            for size in &model.sizes {
                let samples = model.config.hop_length * model.config.subsampling * size.size;
                model.transcribe(&vec![0.0; samples], &prompt)?;
            }
        }
        Ok(model)
    }

    /// The one-hot language prompt for `language` (a code or locale of the prompt
    /// dictionary), or `auto` (detect) for `None`.
    pub(super) fn prompt(&self, language: Option<&str>) -> Result<Vec<f32>, NemotronError> {
        let key = language.unwrap_or("auto");
        let slot = *self
            .config
            .prompts
            .get(key)
            .ok_or_else(|| NemotronError::UnsupportedLanguage(key.to_owned()))?;
        let mut prompt = vec![0f32; self.config.dims.num_prompts];
        *prompt
            .get_mut(slot)
            .ok_or_else(|| NemotronError::Unsupported(format!("prompt slot {slot}")))? = 1.0;
        Ok(prompt)
    }

    /// Encodes `samples` window by window with `prompt`, decoding each window's frames as
    /// they come (the greedy loop carries its state across windows).
    pub(super) fn transcribe(
        &self,
        samples: &[f32],
        prompt: &[f32],
    ) -> Result<Output, NemotronError> {
        let c = &self.config;
        let d = &c.dims;
        let plan = c.windows(samples.len());
        let mut output = Output {
            tokens: Vec::new(),
            windows: plan.len(),
            encode: Duration::ZERO,
            decode: Duration::ZERO,
        };
        if plan.is_empty() {
            return Ok(output);
        }
        let left = c.attention_context[0];
        let mut attn_cache = MultiArray::zeros(&[d.n_layers, left, d.d_model], DataType::Float16)?;
        let mut conv_cache = MultiArray::zeros(
            &[d.n_layers, d.d_model, d.conv_kernel - 1],
            DataType::Float16,
        )?;
        let prompt = MultiArray::from_slice(prompt, &[1, d.num_prompts])?;
        let state = [d.pred_layers, 1, d.pred_hidden];
        let zeros = vec![0f32; state.iter().product()];
        let mut decoding = Loop {
            frames: 0,
            t: 0,
            count: 0,
            last_t: None,
            label: MultiArray::from_slice(&[c.blank as i32], &[1])?,
            h: MultiArray::from_slice(&zeros, &state)?,
            c: MultiArray::from_slice(&zeros, &state)?,
        };
        for window in &plan {
            let start = Instant::now();
            let size = self
                .sizes
                .iter()
                .find(|s| s.size == window.size)
                .ok_or_else(|| NemotronError::Unsupported(format!("window {}", window.size)))?;
            let audio =
                MultiArray::from_slice(&window.audio(samples, c), &[c.audio_samples(window.size)])?;
            let end = MultiArray::from_slice(&[window.end(samples.len(), c) as i32], &[1])?;
            let mel_valid = MultiArray::from_slice(&[window.mel_valid as i32], &[1])?;
            let lead = MultiArray::from_slice(&[window.lead as i32], &[1])?;
            let mel = size
                .frontend
                .predict(&[("audio", &audio), ("end", &end), ("mel_valid", &mel_valid)])?
                .get("mel")?;
            let out = size.encoder.predict(&[
                ("mel", &mel),
                ("lead", &lead),
                ("mel_valid", &mel_valid),
                ("prompt", &prompt),
                ("attn_cache", &attn_cache),
                ("conv_cache", &conv_cache),
            ])?;
            attn_cache = out.get("attn_cache_out")?;
            conv_cache = out.get("conv_cache_out")?;
            let enc = out.get("enc")?.to_f32()?;
            output.encode += start.elapsed();
            let start = Instant::now();
            self.decode(&enc, window, &mut decoding, &mut output.tokens)?;
            output.decode += start.elapsed();
        }
        Ok(output)
    }

    /// Greedy RNN-T decoding of one window's kept frames: NeMo's label looping (batch 1),
    /// as `packages/model-darwin/docs/spec/nemotron-decoding.md` specifies. A blank advances
    /// one frame; a token is emitted at the current frame and its state is kept; after
    /// `max_symbols` emissions at one frame, the frame advances. The prediction network's
    /// output only changes at an emission, so one decoder call scans up to
    /// `decoder_frames` frames to the next emission.
    fn decode(
        &self,
        enc: &[f32],
        window: &Window,
        state: &mut Loop,
        tokens: &mut Vec<(u32, u32)>,
    ) -> Result<(), NemotronError> {
        let hidden = self.config.dims.joint_hidden;
        let k = self.config.decoder_frames;
        let blank = self.config.blank as i32;
        let first = state.frames;
        state.frames += window.valid;
        let mut rows = vec![0f32; k * hidden];
        let block = MultiArray::from_slice(&rows, &[k, hidden])?;
        while state.t < state.frames {
            let row = state.t - first;
            let n = k.min(state.frames - state.t);
            rows.fill(0.0);
            rows[..n * hidden].copy_from_slice(&enc[row * hidden..(row + n) * hidden]);
            block.write(&rows)?;
            let out = self.decoder.predict(&[
                ("enc", &block),
                ("label", &state.label),
                ("h", &state.h),
                ("c", &state.c),
            ])?;
            let best = out.get("tokens")?.to_vec::<i32>()?;
            let Some(emitted) = best[..n].iter().position(|&token| token != blank) else {
                state.t += n;
                continue;
            };
            state.t += emitted;
            let token = best[emitted];
            state.count = if state.last_t == Some(state.t) {
                state.count + 1
            } else {
                1
            };
            state.last_t = Some(state.t);
            tokens.push((token as u32, state.t as u32));
            state.label.write(&[token])?;
            state.h = out.get("h_out")?;
            state.c = out.get("c_out")?;
            if state.count >= self.config.max_symbols {
                state.t += 1;
            }
        }
        Ok(())
    }
}
