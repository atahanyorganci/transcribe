//! The `config.json` of a Cohere Transcribe package, written by `transcribe-export cohere`
//! (`transcribe_models.cohere`), and the reference's chunking of long audio.

use std::collections::HashMap;

use serde::Deserialize;

#[derive(Clone, Debug, Deserialize)]
pub struct Config {
    pub sample_rate: u32,
    /// Samples per feature frame (10 ms).
    pub hop_length: usize,
    /// Feature frames per encoder frame (8: 80 ms).
    pub subsampling: usize,
    /// Version of the Core ML models' signatures; this crate runs
    /// [`super::COREML_VERSIONS`].
    pub coreml_version: u32,
    pub dims: Dims,
    /// Encoder input lengths (samples), ascending: the functions `audio_<n>`.
    pub audio_buckets: Vec<usize>,
    /// Encoder frames of the largest bucket: the length of the decoder's cross-attention.
    pub max_frames: usize,
    /// Encoder segment models `encoder_0` … `encoder_<n - 1>`.
    pub encoder_segments: usize,
    /// Longest chunk (samples, 35 s); audio up to `max_clip - search` is one chunk.
    pub max_clip: usize,
    /// Samples at the end of a chunk searched for the quietest window (5 s).
    pub search: usize,
    /// Samples per energy window (1,600).
    pub energy_window: usize,
    /// End-of-text token.
    pub eos: u32,
    /// Special tokens, skipped in text.
    pub special_tokens: Vec<u32>,
    /// Language -> decoder prompt.
    pub prompts: HashMap<String, Vec<u32>>,
    /// The length of every prompt, which the `prompt` model takes at once (version 2).
    #[serde(default)]
    pub prompt_tokens: Option<usize>,
    /// ISO 639-1 codes of the 14 languages.
    pub languages: Vec<String>,
    /// The language when a request names none (`en`).
    pub default_language: String,
    /// Languages whose chunk texts are joined without a space (`ja`, `zh`).
    pub no_space_languages: Vec<String>,
}

#[derive(Clone, Copy, Debug, Deserialize)]
pub struct Dims {
    pub n_mels: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub ff_dim: usize,
    pub conv_kernel: usize,
    pub subsampling_channels: usize,
    pub dec_model: usize,
    pub dec_layers: usize,
    pub dec_heads: usize,
    pub dec_ff_dim: usize,
    pub dec_positions: usize,
    pub vocab_size: usize,
}

impl Config {
    /// `(start, end)` samples of each chunk, as the reference's feature extractor cuts them:
    /// audio of at most `max_clip - search` samples (30 s) is one chunk; longer audio is cut
    /// into chunks of at most `max_clip` (35 s), each ending at the start of the quietest
    /// `energy_window`-sample window (non-overlapping, the first on ties) of its last
    /// `search` samples, unless the rest of the audio fits. Energies are differences of
    /// sequential `f64` prefix sums of squares, like the Python decoder's.
    pub fn chunks(&self, samples: &[f32]) -> Vec<(usize, usize)> {
        let n = samples.len();
        let (size, search, window) = (self.max_clip, self.search, self.energy_window);
        if n <= size.saturating_sub(search) {
            return vec![(0, n)];
        }
        let mut out = Vec::new();
        let mut start = 0;
        while start < n {
            if start + size >= n {
                out.push((start, n));
                break;
            }
            let lo = start.max(start + size - search);
            let hi = (start + size).min(n);
            let split = if hi - lo <= window {
                (lo + hi) / 2
            } else {
                let mut prefix = Vec::with_capacity(hi - lo + 1);
                let mut sum = 0f64;
                prefix.push(sum);
                for &x in &samples[lo..hi] {
                    sum += f64::from(x) * f64::from(x);
                    prefix.push(sum);
                }
                let mut best = (f64::INFINITY, 0);
                for offset in (0..hi - lo - window).step_by(window) {
                    let energy = prefix[offset + window] - prefix[offset];
                    if energy < best.0 {
                        best = (energy, offset);
                    }
                }
                lo + best.1
            };
            let split = split.clamp(start + 1, n);
            out.push((start, split));
            start = split;
        }
        out.retain(|(a, b)| b > a);
        out
    }

    /// Encoder frames of `samples` audio (the reference's valid length): three stride-2
    /// stages, `ceil(n / 2)` each, over its `n = samples / 160` valid feature frames.
    pub fn valid_frames(&self, samples: usize) -> usize {
        (samples / self.hop_length).div_ceil(8)
    }
}
