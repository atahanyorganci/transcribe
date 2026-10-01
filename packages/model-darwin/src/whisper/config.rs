//! `config.json` written by `export/export_whisper.py`.

use std::collections::BTreeMap;

use serde::Deserialize;

/// Export format this crate reads.
pub const FORMAT: u32 = 1;

#[derive(Clone, Debug, Deserialize)]
pub struct Config {
    pub format: u32,
    pub architecture: String,
    /// e.g. `whisper-tiny.en`.
    pub name: String,
    /// MLX version that wrote the `.mlxfn` files.
    pub mlx_version: String,
    /// Devices with an export (`gpu`, `cpu`).
    pub devices: Vec<String>,
    pub sample_rate: u32,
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
