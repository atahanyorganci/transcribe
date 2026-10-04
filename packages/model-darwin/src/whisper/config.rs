//! The `config.json` of a Whisper package, written by `transcribe-export whisper`
//! (`transcribe_models.whisper`).

use std::collections::BTreeMap;

use serde::Deserialize;

#[derive(Clone, Debug, Deserialize)]
pub struct Config {
    pub sample_rate: u32,
    /// Version of the Core ML models' signatures; this crate runs
    /// [`super::COREML_VERSIONS`].
    pub coreml_version: u32,
    /// Positions of the decoder's self-attention caches (version 2: 256); `None` (version
    /// 1): `dims.n_text_ctx`.
    #[serde(default)]
    pub decoder_positions: Option<usize>,
    /// Tokens of the `prompt` model's block (version 3, multilingual packages: 3,
    /// `<|startoftranscript|>`, language, task; decision `REC-0031`); `None` without one.
    #[serde(default)]
    pub prompt_tokens: Option<usize>,
    /// The encoder length (samples) the `prompt` model takes: the shortest.
    #[serde(default)]
    pub prompt_samples: Option<usize>,
    /// Encoder input lengths (samples) the package has, ascending; the last is
    /// `chunk_samples` (30 s). Only large-v3 and large-v3-turbo have shorter ones
    /// (decision `REC-0016`).
    pub audio_buckets: Vec<usize>,
    /// Samples per encoder window (30 s).
    pub chunk_samples: usize,
    pub dims: Dims,
    pub multilingual: bool,
    pub tokens: SpecialTokens,
    /// ISO 639-1 code -> language token.
    pub languages: BTreeMap<String, u32>,
    /// Suppressed at every step (non-speech symbols, special tokens).
    pub suppress_tokens: Vec<u32>,
    /// Additionally suppressed at the first sampled step (blank, EOT).
    pub suppress_blank: Vec<u32>,
    /// Default maximum number of tokens per window.
    pub max_tokens: usize,
}

impl Config {
    /// Positions the decoder can hold: prompt and sampled tokens of one window.
    pub fn decoder_positions(&self) -> usize {
        self.decoder_positions.unwrap_or(self.dims.n_text_ctx)
    }
}

#[derive(Clone, Copy, Debug, Deserialize)]
pub struct Dims {
    pub n_mels: usize,
    pub n_audio_ctx: usize,
    pub n_audio_state: usize,
    pub n_audio_head: usize,
    pub n_audio_layer: usize,
    pub n_vocab: usize,
    pub n_text_ctx: usize,
    pub n_text_state: usize,
    pub n_text_head: usize,
    pub n_text_layer: usize,
}

#[derive(Clone, Copy, Debug, Deserialize)]
pub struct SpecialTokens {
    pub eot: u32,
    pub sot: u32,
    pub transcribe: u32,
    pub translate: u32,
    pub no_timestamps: u32,
    pub no_speech: u32,
    pub sot_prev: u32,
    pub sot_lm: u32,
    pub timestamp_begin: u32,
}
