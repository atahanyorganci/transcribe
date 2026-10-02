//! NVIDIA Nemotron 3.5 ASR (40 locales, 28 languages ready for transcription) offline on
//! Core ML, from packages exported by `transcribe-export nemotron` (`packages/models`).
//!
//! The package's architecture is `nemotron-rnnt`, its vocabulary `sentencepiece`, and its
//! Core ML models a front end and a cache-aware encoder (one function per window size,
//! [`Config::windows`]) and a decoder that runs one greedy RNN-T step per call. The encoder
//! carries its attention and convolution caches from window to window, so audio of any
//! length decodes like NeMo's whole-utterance (offline) transcription, in fixed-size
//! windows. A language prompt selects the language, or `auto` lets the model detect it; the
//! model emits a language tag after each sentence, which sets [`Transcript::language`] and
//! is dropped from the text.
//!
//! Decoding is specified in `packages/model-darwin/docs/spec/nemotron-decoding.md`;
//! `transcribe_models.nemotron.Nemotron` (Python) implements the same rules, and the tests
//! reproduce its transcripts token for token.

mod config;
mod model;

use std::{collections::HashMap, path::Path, sync::Mutex, time::Duration};

use transcribe_core::{
    Audio, AudioError, ModelInfo, Task, TranscribeOptions, Transcriber, Transcript,
};

use self::model::Model;
pub use self::{
    config::{Config, Dims, Window, subsampled},
    model::COREML_VERSION,
};
use crate::{
    ComputeUnits, Stats,
    package::{Package, PackageError},
    parakeet::{Vocab, VocabError},
    transducer,
};

/// `architecture` of Nemotron packages.
pub const ARCHITECTURE: &str = "nemotron-rnnt";

#[derive(Debug, thiserror::Error)]
pub enum NemotronError {
    #[error(transparent)]
    CoreMl(#[from] transcribe_coreml::Error),
    #[error(transparent)]
    Audio(#[from] AudioError),
    #[error(transparent)]
    Package(#[from] PackageError),
    #[error("parsing the vocabulary: {0}")]
    Vocab(#[from] VocabError),
    #[error("unsupported model: {0}")]
    Unsupported(String),
    #[error("language `{0}` is not supported by this model")]
    UnsupportedLanguage(String),
    #[error("Nemotron transcribes only; translation is not supported")]
    TranslateUnsupported,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NemotronOptions {
    /// Run every model once while loading (every window size), so the first transcription
    /// doesn't pay for setting them up on their devices.
    pub warmup: bool,
    /// Run every model on these compute units instead of the ones the package records.
    pub compute_units: Option<ComputeUnits>,
}

impl Default for NemotronOptions {
    fn default() -> Self {
        Self {
            warmup: true,
            compute_units: None,
        }
    }
}

/// A decoded token: id and encoder frame (80 ms each, from the start of the audio).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Token {
    pub id: u32,
    pub frame: u32,
}

/// A loaded Nemotron model; a `Send + Sync` handle to its Core ML models.
pub struct Nemotron {
    config: Config,
    info: ModelInfo,
    vocab: Vocab,
    /// Token id -> language code of the language tags.
    tags: HashMap<u32, String>,
    /// `Model` is `Send`, not `Sync`: the mutex is only ever taken through `&mut`.
    model: Mutex<Model>,
    stats: Stats,
}

impl std::fmt::Debug for Nemotron {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Nemotron")
            .field("info", &self.info)
            .finish_non_exhaustive()
    }
}

impl Nemotron {
    /// Loads the package in `dir` (e.g. `models/nemotron-3.5-asr-0.6b`).
    pub fn load(dir: impl AsRef<Path>, options: NemotronOptions) -> Result<Self, NemotronError> {
        Self::from_package(Package::open(dir)?, options)
    }

    pub fn from_package(package: Package, options: NemotronOptions) -> Result<Self, NemotronError> {
        let manifest = package.manifest();
        if manifest.architecture != ARCHITECTURE {
            return Err(NemotronError::Unsupported(format!(
                "architecture `{}` (expected `{ARCHITECTURE}`)",
                manifest.architecture
            )));
        }
        let config: Config = package.config()?;
        let vocab = Vocab::parse(&String::from_utf8_lossy(
            &package.vocabulary("sentencepiece")?,
        ))?;
        let tags = config
            .language_tags
            .iter()
            .map(|(id, code)| {
                id.parse::<u32>()
                    .map(|id| (id, code.clone()))
                    .map_err(|_| NemotronError::Unsupported(format!("language tag id `{id}`")))
            })
            .collect::<Result<_, _>>()?;
        let info = ModelInfo {
            name: manifest.name.clone(),
            sample_rate: config.sample_rate,
            languages: config.languages.clone(),
            translate: false,
        };
        let model = Model::load(&package, config.clone(), &options)?;
        Ok(Self {
            config,
            info,
            vocab,
            tags,
            model: Mutex::new(model),
            stats: Stats::default(),
        })
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    pub fn vocab(&self) -> &Vocab {
        &self.vocab
    }

    /// Timings of the last transcription.
    pub fn stats(&self) -> Stats {
        self.stats
    }

    /// Every token of `samples` in `language` (a code or locale of the prompt dictionary;
    /// `None` detects it), language tags included.
    pub fn tokens(
        &mut self,
        samples: &[f32],
        language: Option<&str>,
    ) -> Result<Vec<Token>, NemotronError> {
        let model = self
            .model
            .get_mut()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let prompt = model.prompt(language)?;
        let output = model.transcribe(samples, &prompt)?;
        self.stats = Stats {
            windows: output.windows,
            encode: output.encode,
            decode: output.decode,
            tokens: output.tokens.len(),
        };
        Ok(output
            .tokens
            .into_iter()
            .map(|(id, frame)| Token { id, frame })
            .collect())
    }

    /// The language of the most frequent tag among `tokens` (the first on ties), if any.
    pub fn detected(&self, tokens: &[Token]) -> Option<String> {
        let mut counts: Vec<(&String, usize)> = Vec::new(); // in order of first appearance
        for code in tokens.iter().filter_map(|t| self.tags.get(&t.id)) {
            match counts.iter_mut().find(|(seen, _)| *seen == code) {
                Some(entry) => entry.1 += 1,
                None => counts.push((code, 1)),
            }
        }
        counts
            .into_iter()
            .fold(
                None,
                |best: Option<(&String, usize)>, (code, n)| match best {
                    Some((_, most)) if most >= n => best,
                    _ => Some((code, n)),
                },
            )
            .map(|(code, _)| code.clone())
    }

    /// Start and end (s) of each token: its frame, one frame long (NeMo's RNN-T
    /// timestamps).
    pub fn token_times(&self, tokens: &[Token]) -> Vec<(f64, f64)> {
        let frame = self.config.frame_samples() as f64 / f64::from(self.config.sample_rate);
        tokens
            .iter()
            .map(|t| {
                let start = f64::from(t.frame) * frame;
                (start, start + frame)
            })
            .collect()
    }
}

impl Transcriber for Nemotron {
    type Error = NemotronError;

    fn info(&self) -> &ModelInfo {
        &self.info
    }

    /// See the module documentation. `language` is a code of [`ModelInfo::languages`] or a
    /// locale of the prompt dictionary (`de-DE`); `None` detects it. With `timestamps`, one
    /// segment per sentence; without, one segment for the whole audio.
    /// `max_tokens_per_segment` doesn't apply.
    fn transcribe(
        &mut self,
        audio: Audio<'_>,
        options: &TranscribeOptions,
    ) -> Result<Transcript, NemotronError> {
        audio.require_sample_rate(self.config.sample_rate)?;
        if options.task == Task::Translate {
            return Err(NemotronError::TranslateUnsupported);
        }
        let requested = options.language.as_deref();
        if let Some(code) = requested
            && !self.config.prompts.contains_key(code)
        {
            return Err(NemotronError::UnsupportedLanguage(code.to_owned()));
        }
        let samples = audio.samples();
        let all = self.tokens(samples, requested)?;
        let detected = self.detected(&all);
        let tokens: Vec<Token> = all
            .into_iter()
            .filter(|t| !self.tags.contains_key(&t.id))
            .collect();
        let ids: Vec<u32> = tokens.iter().map(|t| t.id).collect();
        let segments = if options.timestamps {
            transducer::sentences(&self.vocab, &ids, &self.token_times(&tokens))
        } else {
            let duration = samples.len() as f64 / f64::from(self.config.sample_rate);
            transducer::whole(&self.vocab, ids, Duration::from_secs_f64(duration))
        };
        let language = requested
            .map(|code| code.split('-').next().unwrap_or(code).to_owned())
            .or(detected);
        Ok(Transcript::from_segments(segments, language))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> Config {
        serde_json::from_value(serde_json::json!({
            "sample_rate": 16000, "hop_length": 160, "n_fft": 512, "subsampling": 8,
            "coreml_version": 1,
            "dims": {"n_mels": 128, "d_model": 1024, "n_layers": 24, "n_heads": 8, "ff_dim": 4096,
                "conv_kernel": 9, "subsampling_channels": 256, "pred_hidden": 640, "pred_layers": 2,
                "joint_hidden": 640, "vocab_size": 13087, "num_prompts": 128, "prompt_hidden": 2048},
            "blank": 13087, "max_symbols": 10, "decoder_frames": 8, "attention_context": [56, 13], "mel_cache": 9,
            "lead": 16, "drop": 2, "windows": [98, 196, 392], "prompts": {"en": 0, "auto": 101},
            "language_tags": {"4": "en"}, "languages": ["en"], "punctuation": ["."]
        }))
        .unwrap()
    }

    #[test]
    fn windows_add_up_to_nemos_encoded_length() {
        // The Python decoder's tests check the same lengths.
        let c = config();
        for samples in [
            160, 320, 1279, 1280, 16_000, 112_000, 176_000, 125_600, 501_760, 501_920, 991_234,
        ] {
            let plan = c.windows(samples);
            assert_eq!(
                plan.iter().map(|w| w.valid).sum::<usize>(),
                subsampled(samples / 160),
                "{samples}"
            );
            assert_eq!((plan[0].start, plan[0].lead), (-16, 16));
            let mut position = 8 * plan[0].size as isize - 7;
            for w in &plan[1..] {
                assert_eq!((w.lead, w.start), (0, position - 9));
                position += 8 * w.size as isize;
            }
            assert!(plan[..plan.len() - 1].iter().all(|w| w.valid == w.size));
        }
        assert!(c.windows(159).is_empty());
        // 62 s: two windows of 392 frames, as in the Python twin's reference.
        let plan = c.windows(989_120);
        assert_eq!(plan.iter().map(|w| w.size).collect::<Vec<_>>(), [392, 392]);
    }

    #[test]
    fn window_audio_slices() {
        let c = config();
        let w = c.windows(16_000)[0];
        let audio: Vec<f32> = (1..=16_000).map(|x| x as f32).collect();
        let sliced = w.audio(&audio, &c);
        assert_eq!(sliced.len(), c.audio_samples(w.size));
        let first = (-w.sample_start(&c)) as usize;
        assert_eq!(first, 160 * 16 + 257);
        assert!(sliced[..first].iter().all(|&x| x == 0.0));
        assert_eq!((sliced[first], sliced[first + 15_999]), (1.0, 16_000.0));
        assert!(sliced[first + 16_000..].iter().all(|&x| x == 0.0));
        assert_eq!(w.end(16_000, &c), (first + 16_000) as isize);
    }
}
