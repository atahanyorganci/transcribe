//! The Core ML side of [`super::Nemotron`]: the package's three models.
//!
//! - `frontend` (CPU, float32), one function per window (`window_<N>_chunk_<C>`):
//!   `(audio [160 (F - 1) + 513], end [1], mel_valid [1]) -> mel [1, n_mels, F]`, F = 8 N + 9;
//! - `encoder` (Neural Engine, float16), the same functions: `(mel, lead [1], mel_valid [1],
//!   cached [1], attn_cache, conv_cache[, prompt [1, num_prompts]]) -> (enc [1, N,
//!   joint_hidden] f32, attn_cache_out, conv_cache_out)`: one window of the cache-aware
//!   encoder with attention chunks of C frames, the caches carried to the next window;
//! - the decoder step, natively from `weights.decoder` (version 3, int8, decision
//!   `REC-0030`, [`crate::native_decoder`]): the prediction network once per emitted token,
//!   the joint once per frame; the host runs the loop. Version 2 has a Core ML `decoder`,
//!   the prediction network on the last label and the joint over a block of frames, `(enc
//!   [K, joint_hidden], label [1], h, c) -> (tokens [K], h_out, c_out)`, K =
//!   `decoder_frames`.
//!
//! Functions load on first use: the offline windows when the model loads, a stream's window
//! when a stream first uses it. `transcribe_models.nemotron.Nemotron` (Python) is its twin
//! (decoding in `transcribe_models.decode.nemotron`).

use std::{cell::RefCell, collections::HashMap, time::Instant};

use transcribe_coreml::{ComputeUnits, DataType, Model as CoreMlModel, MultiArray};

use super::{Config, NemotronError, NemotronOptions, Planner, Window};
use crate::{
    Stats,
    common::{Boost, EncoderTimes, argmax},
    native_decoder::{self, NativeDecoder, Scratch},
    package::Package,
    profile::{guard, span},
};

/// Version of the Core ML models' signatures the exporter writes (`coreml_version`).
pub const COREML_VERSION: u32 = 3;
/// Versions this crate runs: 2 (a Core ML decoder over blocks of frames) and 3 (the
/// decoder step runs natively from int8 weights, decision `REC-0030`).
pub const COREML_VERSIONS: &[u32] = &[2, COREML_VERSION];

pub(super) fn function_name(size: usize, chunk: usize) -> String {
    format!("window_{size}_chunk_{chunk}")
}

/// The models of one window function.
struct Function {
    frontend: CoreMlModel,
    encoder: CoreMlModel,
    /// The front end's audio input, rewritten for every window.
    audio: MultiArray,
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
    prediction: Prediction,
}

/// The prediction network's side of the loop: the last label and the state.
enum Prediction {
    /// A Core ML decoder (version 2).
    CoreMl {
        label: MultiArray,
        h: MultiArray,
        c: MultiArray,
        /// The decoder's outputs, written in place (`predict_into`): the state after a
        /// call, which becomes `h`, `c` when it emits a token, and the block's tokens.
        h_next: MultiArray,
        c_next: MultiArray,
        best: MultiArray,
    },
    /// The native step (version 3): the state before `label` and after it with `g`, its
    /// `joint.pred` output, computed when `stale` (after an emission or a restart).
    Native {
        label: usize,
        state: native_decoder::State,
        next: native_decoder::State,
        g: Vec<f32>,
        stale: bool,
    },
}

impl Greedy {
    fn new(config: &Config, chunk: usize, native: bool) -> Result<Self, NemotronError> {
        let d = &config.dims;
        let prediction = if native {
            let state = native_decoder::State::zeros(d.pred_layers, d.pred_hidden);
            Prediction::Native {
                label: config.blank as usize,
                next: state.clone(),
                state,
                g: vec![0.0; d.joint_hidden],
                stale: true,
            }
        } else {
            let state = [d.pred_layers, 1, d.pred_hidden];
            Prediction::CoreMl {
                label: MultiArray::from_slice(&[config.blank as i32], &[1])?,
                h: MultiArray::zeros(&state, DataType::Float32)?,
                c: MultiArray::zeros(&state, DataType::Float32)?,
                h_next: MultiArray::zeros(&state, DataType::Float32)?,
                c_next: MultiArray::zeros(&state, DataType::Float32)?,
                best: MultiArray::zeros(&[config.decoder_frames], DataType::Int32)?,
            }
        };
        Ok(Self {
            chunk,
            t: 0,
            count: 0,
            last_t: None,
            stop: None,
            prediction,
        })
    }

    /// If decoding reached a restart: resets the decoder and returns the frame where the
    /// encoder restarts (the frames from there on are dropped).
    fn restart(&mut self, config: &Config) -> Result<Option<usize>, NemotronError> {
        let Some(stop) = self.stop.filter(|&stop| self.t >= stop) else {
            return Ok(None);
        };
        let native = matches!(self.prediction, Prediction::Native { .. });
        *self = Self::new(config, self.chunk, native)?;
        self.t = stop;
        Ok(Some(stop))
    }

    /// Records an emission of `token` at the current frame (NeMo's label looping): the
    /// emission count at this frame, the restart after an utterance end, the frame advance
    /// after `max_symbols` emissions.
    fn emitted(&mut self, token: u32, config: &Config, tokens: &mut Vec<(u32, u32)>) {
        self.count = if self.last_t == Some(self.t) {
            self.count + 1
        } else {
            1
        };
        self.last_t = Some(self.t);
        tokens.push((token, self.t as u32));
        if config.boundaries().contains(&token) && self.stop.is_none() {
            self.stop = Some((self.t / self.chunk + 1) * self.chunk);
        }
    }

    /// The frame advance after `max_symbols` emissions at one frame (after
    /// [`Greedy::emitted`] and the state swap).
    fn advance_after_emission(&mut self, config: &Config) {
        if self.count >= config.max_symbols {
            self.t += 1;
        }
    }
}

/// The decoder step: Core ML's (version 2) or native (version 3).
enum Decoder {
    CoreMl(CoreMlModel),
    Native(Box<NativeDecoder>),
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
    decoder: Decoder,
}

impl Model {
    pub(super) fn load(
        package: &Package,
        config: Config,
        options: &NemotronOptions,
    ) -> Result<Self, NemotronError> {
        if !COREML_VERSIONS.contains(&config.coreml_version) {
            return Err(NemotronError::Unsupported(format!(
                "Core ML version {} (this crate runs {COREML_VERSIONS:?}); re-export the model",
                config.coreml_version
            )));
        }
        let units = options.compute_units;
        let decoder = if config.coreml_version >= 3 {
            let native =
                NativeDecoder::from_bytes(&package.weights("decoder", native_decoder::KIND)?)?;
            let labels = config.blank as usize + 1;
            if native.outputs() != labels
                || native.labels() != labels
                || native.joint_hidden() != config.dims.joint_hidden
            {
                return Err(NemotronError::Unsupported(
                    "the decoder weights don't match the config's dimensions".into(),
                ));
            }
            Decoder::Native(Box::new(native))
        } else {
            Decoder::CoreMl(package.load_model("decoder", None, units)?)
        };
        let mut model = Self {
            decoder,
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
            audio: MultiArray::zeros(&[self.config.audio_samples(size)], DataType::Float32)?,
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
            greedy: Greedy::new(
                c,
                planner.chunk(),
                matches!(self.decoder, Decoder::Native(_)),
            )?,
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
            let audio = &function.audio;
            audio.write(&window.audio(samples, offset, c))?;
            let end = MultiArray::from_slice(&[window.end(total, c) as i32], &[1])?;
            let mel_valid = MultiArray::from_slice(&[window.mel_valid as i32], &[1])?;
            let lead = MultiArray::from_slice(&[window.lead as i32], &[1])?;
            let cached = MultiArray::from_slice(&[window.cached as i32], &[1])?;
            drop(input);
            let features = span("frontend.predict", || {
                function.frontend.predict(&[
                    ("audio", audio),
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
    /// prediction network's output only changes at an emission: the native step runs it once
    /// per emission and the joint once per frame; a Core ML decoder scans up to
    /// `decoder_frames` frames to the next emission per call.
    fn decode(
        &self,
        enc: &[f32],
        window: &Window,
        state: &mut Greedy,
        tokens: &mut Vec<(u32, u32)>,
        stats: &mut Stats,
    ) -> Result<(), NemotronError> {
        debug_assert!(state.t >= window.frame);
        match &self.decoder {
            Decoder::Native(decoder) => {
                self.decode_native(decoder, enc, window, state, tokens, stats);
                Ok(())
            }
            Decoder::CoreMl(decoder) => {
                self.decode_coreml(decoder, enc, window, state, tokens, stats)
            }
        }
    }

    /// The last frame (exclusive) this window decodes to: its kept frames, or a restart.
    fn limit(window: &Window, state: &Greedy) -> usize {
        let limit = window.frame + window.valid;
        state.stop.map_or(limit, |stop| limit.min(stop))
    }

    /// [`Model::decode`] with the native step: the joint is a decoder call in `stats`, the
    /// prediction network's time counts as decoder time.
    fn decode_native(
        &self,
        decoder: &NativeDecoder,
        enc: &[f32],
        window: &Window,
        state: &mut Greedy,
        tokens: &mut Vec<(u32, u32)>,
        stats: &mut Stats,
    ) {
        let hidden = self.config.dims.joint_hidden;
        let blank = self.config.blank as usize;
        let (mut joint_scratch, mut predict_scratch) = (Scratch::default(), Scratch::default());
        let mut logits = vec![0f32; decoder.outputs()];
        while state.t < Self::limit(window, state) {
            let Prediction::Native {
                label,
                state: lstm,
                next,
                g,
                stale,
            } = &mut state.prediction
            else {
                unreachable!("a native decoder's loop state is native");
            };
            if *stale {
                let start = Instant::now();
                span("decoder.predict", || {
                    decoder.predict(*label, lstm, next, g, &mut predict_scratch)
                });
                stats.decoder += start.elapsed();
                *stale = false;
            }
            let row = state.t - window.frame;
            let frame = &enc[row * hidden..(row + 1) * hidden];
            stats.decoder_call(|| {
                span("decoder.joint", || {
                    decoder.joint(frame, g, &mut logits, &mut joint_scratch)
                })
            });
            let token = span("decoder.output", || argmax(&logits));
            if token == blank {
                state.t += 1;
                continue;
            }
            *label = token;
            std::mem::swap(lstm, next);
            *stale = true;
            state.emitted(token as u32, &self.config, tokens);
            state.advance_after_emission(&self.config);
        }
    }

    /// [`Model::decode`] with a Core ML decoder (version 2), a block of frames per call.
    fn decode_coreml(
        &self,
        decoder: &CoreMlModel,
        enc: &[f32],
        window: &Window,
        state: &mut Greedy,
        tokens: &mut Vec<(u32, u32)>,
        stats: &mut Stats,
    ) -> Result<(), NemotronError> {
        let hidden = self.config.dims.joint_hidden;
        let k = self.config.decoder_frames;
        let blank = self.config.blank as i32;
        let block = MultiArray::zeros(&[k, hidden], DataType::Float32)?;
        loop {
            let limit = Self::limit(window, state);
            if state.t >= limit {
                break;
            }
            let Prediction::CoreMl {
                label,
                h,
                c,
                h_next,
                c_next,
                best,
            } = &mut state.prediction
            else {
                unreachable!("a Core ML decoder's loop state is Core ML's");
            };
            let row = state.t - window.frame;
            let n = k.min(limit - state.t);
            span("decoder.input", || {
                block.write_padded(&enc[row * hidden..(row + n) * hidden])
            })?;
            stats.decoder_call(|| {
                span("decoder.predict", || {
                    decoder.predict_into(
                        &[("enc", &block), ("label", label), ("h", h), ("c", c)],
                        &[("tokens", best), ("h_out", h_next), ("c_out", c_next)],
                    )
                })
            })?;
            let _output = guard("decoder.output");
            let tokens_out = best.to_vec::<i32>()?;
            let Some(emitted) = tokens_out[..n].iter().position(|&token| token != blank) else {
                state.t += n;
                continue;
            };
            let token = tokens_out[emitted] as u32;
            label.write(&[token as i32])?;
            std::mem::swap(h, h_next);
            std::mem::swap(c, c_next);
            state.t += emitted;
            state.emitted(token, &self.config, tokens);
            state.advance_after_emission(&self.config);
        }
        Ok(())
    }
}
