//! The Core ML side of [`super::Nemotron`]: the package's three models.
//!
//! - `frontend` (CPU, float32), one function per window (`window_<N>_chunk_<C>`):
//!   `(audio [160 (F - 1) + 513], end [1], mel_valid [1]) -> mel [1, n_mels, F]`, F = 8 N + 9;
//! - `encoder` (Neural Engine, float16), the same functions: `(mel, lead [1], mel_valid [1],
//!   cached [1], attn_cache, conv_cache[, prompt [1, num_prompts]]) -> (enc [1, N,
//!   joint_hidden] f32, attn_cache_out, conv_cache_out)`: one window of the cache-aware
//!   encoder with attention chunks of C frames, the caches carried to the next window;
//! - `decoder`: the prediction network on the last label and the joint over a block of
//!   frames, `(enc [K, joint_hidden], label [1], h, c) -> (tokens [K], h_out, c_out)`, K =
//!   `decoder_frames`; the host runs the loop.
//!
//! Functions load on first use: the offline windows when the model loads, a stream's window
//! when a stream first uses it. `transcribe_models.nemotron.Nemotron` (Python) is its twin
//! (decoding in `transcribe_models.decode.nemotron`).

use std::{cell::RefCell, collections::HashMap, time::Instant};

use transcribe_coreml::{ComputeUnits, DataType, Model as CoreMlModel, MultiArray};

use super::{Config, NemotronError, NemotronOptions, Planner, Window};
use crate::{
    Stats,
    common::{Boost, EncoderTimes},
    package::Package,
    profile::{guard, span},
};

/// Version of the Core ML models' signatures this crate runs (`coreml_version`).
pub const COREML_VERSION: u32 = 2;

pub(super) fn function_name(size: usize, chunk: usize) -> String {
    format!("window_{size}_chunk_{chunk}")
}

/// The models of one window function.
struct Function {
    frontend: CoreMlModel,
    encoder: CoreMlModel,
}

/// NeMo's greedy RNN-T loop (label looping, batch 1), carried from window to window: the
/// current frame, the emissions at the last emission frame, the last emitted label and the
/// prediction network's state. An utterance end (`<EOU>`, `<EOB>`) emitted in an attention
/// chunk stops decoding at the next chunk (`stop`), where the decoder and the encoder's
/// caches restart.
struct Greedy {
    chunk: usize,
    t: usize,
    count: u32,
    last_t: Option<usize>,
    stop: Option<usize>,
    label: MultiArray,
    h: MultiArray,
    c: MultiArray,
    /// The decoder's outputs, written in place (`predict_into`): the state after a call,
    /// which becomes `h`, `c` when it emits a token, and the block's tokens.
    h_next: MultiArray,
    c_next: MultiArray,
    best: MultiArray,
}

impl Greedy {
    fn new(config: &Config, chunk: usize) -> Result<Self, NemotronError> {
        let state = [config.dims.pred_layers, 1, config.dims.pred_hidden];
        Ok(Self {
            chunk,
            t: 0,
            count: 0,
            last_t: None,
            stop: None,
            label: MultiArray::from_slice(&[config.blank as i32], &[1])?,
            h: MultiArray::zeros(&state, DataType::Float32)?,
            c: MultiArray::zeros(&state, DataType::Float32)?,
            h_next: MultiArray::zeros(&state, DataType::Float32)?,
            c_next: MultiArray::zeros(&state, DataType::Float32)?,
            best: MultiArray::zeros(&[config.decoder_frames], DataType::Int32)?,
        })
    }

    /// If decoding reached a restart: resets the decoder and returns the frame where the
    /// encoder restarts (the frames from there on are dropped).
    fn restart(&mut self, config: &Config) -> Result<Option<usize>, NemotronError> {
        let Some(stop) = self.stop.filter(|&stop| self.t >= stop) else {
            return Ok(None);
        };
        *self = Self::new(config, self.chunk)?;
        self.t = stop;
        Ok(Some(stop))
    }
}

/// The state of one transcription or stream: the window plan, the encoder's caches, the
/// greedy loop, the language prompt, and timings.
pub(super) struct Session {
    planner: Planner,
    greedy: Greedy,
    attn_cache: MultiArray,
    conv_cache: MultiArray,
    prompt: Option<MultiArray>,
    /// Timings so far (`tokens` unset).
    pub stats: Stats,
}

impl Session {
    /// Global index of the first sample the next window reads.
    pub fn next_sample(&self, config: &Config) -> isize {
        self.planner.next_sample(config)
    }
}

pub(super) struct Model {
    config: Config,
    /// For the functions that load on first use.
    package: Box<Package>,
    units: Option<ComputeUnits>,
    warmup: bool,
    boost: bool,
    functions: HashMap<(usize, usize), Function>,
    /// Fastest encoder time per window size.
    encoder_times: RefCell<EncoderTimes>,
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
        let mut model = Self {
            decoder: package.load_model("decoder", None, units)?,
            package: Box::new(package.clone()),
            units,
            warmup: options.warmup,
            boost: options.boost,
            functions: HashMap::new(),
            encoder_times: RefCell::default(),
            config,
        };
        let chunk = model.config.attention_context[1] + 1;
        for size in model.config.windows.clone() {
            model.function(size, chunk)?;
        }
        Ok(model)
    }

    /// Loads the function of windows of `size` frames with chunks of `chunk` if it isn't
    /// loaded; with `warmup`, runs it once (the first prediction of a model sets it up on its
    /// device).
    pub(super) fn function(&mut self, size: usize, chunk: usize) -> Result<(), NemotronError> {
        if self.functions.contains_key(&(size, chunk)) {
            return Ok(());
        }
        let name = Some(function_name(size, chunk));
        let function = Function {
            frontend: self
                .package
                .load_model("frontend", name.clone(), self.units)?,
            encoder: self.package.load_model("encoder", name, self.units)?,
        };
        self.functions.insert((size, chunk), function);
        if self.warmup {
            // A window of N frames is at most 8 N mel frames of audio.
            let samples = vec![0.0; self.config.frame_samples() * size];
            let prompt = self.prompt(None)?;
            let mut session = self.session(Planner::new(vec![size], chunk), prompt)?;
            self.run(&mut session, &samples, 0, true, &mut Vec::new())?;
            // A first prediction is slow: it doesn't predict encoder times.
            self.encoder_times.borrow_mut().forget(size);
        }
        Ok(())
    }

    /// The one-hot language prompt for `language` (a code or locale of the prompt
    /// dictionary), or `auto` (detect) for `None`; `None` for models without a prompt, which
    /// take their languages' codes.
    pub(super) fn prompt(&self, language: Option<&str>) -> Result<Option<Vec<f32>>, NemotronError> {
        if self.config.prompts.is_empty() {
            return match language {
                Some(code)
                    if !self
                        .config
                        .languages
                        .iter()
                        .any(|l| Some(l.as_str()) == code.split('-').next()) =>
                {
                    Err(NemotronError::UnsupportedLanguage(code.to_owned()))
                }
                _ => Ok(None),
            };
        }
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
        Ok(Some(prompt))
    }

    /// A session over `planner`'s windows with `prompt`; its functions must be loaded.
    pub(super) fn session(
        &self,
        planner: Planner,
        prompt: Option<Vec<f32>>,
    ) -> Result<Session, NemotronError> {
        let c = &self.config;
        let d = &c.dims;
        let left = c.attention_context[0];
        Ok(Session {
            greedy: Greedy::new(c, planner.chunk())?,
            planner,
            attn_cache: MultiArray::zeros(&[d.n_layers, left, d.d_model], DataType::Float16)?,
            conv_cache: MultiArray::zeros(
                &[d.n_layers, d.d_model, d.conv_kernel - 1],
                DataType::Float16,
            )?,
            prompt: prompt
                .map(|p| MultiArray::from_slice(&p, &[1, d.num_prompts]))
                .transpose()?,
            stats: Stats::default(),
        })
    }

    /// Encodes and decodes the windows `session` has for the audio so far (`samples` from
    /// global sample `offset` on; `ended`: there is no more), restarting the encoder where
    /// the decoder restarts. Pushes the tokens (`(id, frame)`, frames from the start of the
    /// audio) to `tokens`.
    pub(super) fn run(
        &self,
        session: &mut Session,
        samples: &[f32],
        offset: usize,
        ended: bool,
        tokens: &mut Vec<(u32, u32)>,
    ) -> Result<(), NemotronError> {
        let c = &self.config;
        let total = offset + samples.len();
        let mut boost = None;
        while let Some(window) = session.planner.next(c, total, ended) {
            boost.get_or_insert_with(|| {
                Boost::start(self.boost, self.encoder_times.borrow().delay(window.size))
            });
            let start = Instant::now();
            let function = self
                .functions
                .get(&(window.size, window.chunk))
                .ok_or_else(|| {
                    NemotronError::Unsupported(function_name(window.size, window.chunk))
                })?;
            let input = guard("frontend.input");
            let audio = MultiArray::from_slice(
                &window.audio(samples, offset, c),
                &[c.audio_samples(window.size)],
            )?;
            let end = MultiArray::from_slice(&[window.end(total, c) as i32], &[1])?;
            let mel_valid = MultiArray::from_slice(&[window.mel_valid as i32], &[1])?;
            let lead = MultiArray::from_slice(&[window.lead as i32], &[1])?;
            let cached = MultiArray::from_slice(&[window.cached as i32], &[1])?;
            drop(input);
            let features = span("frontend.predict", || {
                function.frontend.predict(&[
                    ("audio", &audio),
                    ("end", &end),
                    ("mel_valid", &mel_valid),
                ])
            })?;
            let mel = span("frontend.output", || features.get("mel"))?;
            session.stats.frontend += start.elapsed();
            let start = Instant::now();
            let mut inputs = vec![
                ("mel", &mel),
                ("lead", &lead),
                ("mel_valid", &mel_valid),
                ("cached", &cached),
                ("attn_cache", &session.attn_cache),
                ("conv_cache", &session.conv_cache),
            ];
            if let Some(prompt) = &session.prompt {
                inputs.push(("prompt", prompt));
            }
            let out = span("encoder.predict", || function.encoder.predict(&inputs))?;
            let output = guard("encoder.output");
            session.attn_cache = out.get("attn_cache_out")?;
            session.conv_cache = out.get("conv_cache_out")?;
            let enc = out.get("enc")?.to_f32()?;
            drop(output);
            self.encoder_times
                .borrow_mut()
                .record(window.size, start.elapsed());
            session.stats.windows += 1;
            session.stats.encode += start.elapsed();
            let start = Instant::now();
            self.decode(
                &enc,
                &window,
                &mut session.greedy,
                tokens,
                &mut session.stats,
            )?;
            if let Some(frame) = session.greedy.restart(c)? {
                session.planner.restart(c, frame);
            }
            session.stats.decode += start.elapsed();
        }
        Ok(())
    }

    /// Greedy RNN-T decoding of one window's kept frames, up to a restart: NeMo's label
    /// looping (batch 1), as `packages/model-darwin/docs/spec/nemotron-decoding.md`
    /// specifies. A blank advances one frame; a token is emitted at the current frame and its
    /// state is kept; after `max_symbols` emissions at one frame, the frame advances. The
    /// prediction network's output only changes at an emission, so one decoder call scans up
    /// to `decoder_frames` frames to the next emission.
    fn decode(
        &self,
        enc: &[f32],
        window: &Window,
        state: &mut Greedy,
        tokens: &mut Vec<(u32, u32)>,
        stats: &mut Stats,
    ) -> Result<(), NemotronError> {
        let hidden = self.config.dims.joint_hidden;
        let k = self.config.decoder_frames;
        let blank = self.config.blank as i32;
        let boundaries = self.config.boundaries();
        let first = window.frame;
        debug_assert!(state.t >= first);
        let mut rows = vec![0f32; k * hidden];
        let block = MultiArray::from_slice(&rows, &[k, hidden])?;
        loop {
            let mut limit = first + window.valid;
            if let Some(stop) = state.stop {
                limit = limit.min(stop);
            }
            if state.t >= limit {
                break;
            }
            let row = state.t - first;
            let n = k.min(limit - state.t);
            span("decoder.input", || {
                rows.fill(0.0);
                rows[..n * hidden].copy_from_slice(&enc[row * hidden..(row + n) * hidden]);
                block.write(&rows)
            })?;
            stats.decoder_call(|| {
                span("decoder.predict", || {
                    self.decoder.predict_into(
                        &[
                            ("enc", &block),
                            ("label", &state.label),
                            ("h", &state.h),
                            ("c", &state.c),
                        ],
                        &[
                            ("tokens", &state.best),
                            ("h_out", &state.h_next),
                            ("c_out", &state.c_next),
                        ],
                    )
                })
            })?;
            let _output = guard("decoder.output");
            let best = state.best.to_vec::<i32>()?;
            let Some(emitted) = best[..n].iter().position(|&token| token != blank) else {
                state.t += n;
                continue;
            };
            state.t += emitted;
            let token = best[emitted] as u32;
            state.count = if state.last_t == Some(state.t) {
                state.count + 1
            } else {
                1
            };
            state.last_t = Some(state.t);
            tokens.push((token, state.t as u32));
            state.label.write(&[token as i32])?;
            std::mem::swap(&mut state.h, &mut state.h_next);
            std::mem::swap(&mut state.c, &mut state.c_next);
            if boundaries.contains(&token) && state.stop.is_none() {
                state.stop = Some((state.t / state.chunk + 1) * state.chunk);
            }
            if state.count >= self.config.max_symbols {
                state.t += 1;
            }
        }
        Ok(())
    }
}
