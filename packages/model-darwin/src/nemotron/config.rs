//! The `config.json` of a Nemotron package, written by `transcribe-export nemotron`
//! (`transcribe_models.nemotron`), and the window plan of its encoder.

use std::collections::HashMap;

use serde::Deserialize;

#[derive(Clone, Debug, Deserialize)]
pub struct Config {
    pub sample_rate: u32,
    /// Samples per feature frame (10 ms).
    pub hop_length: usize,
    /// STFT size (samples) of a feature frame.
    pub n_fft: usize,
    /// Feature frames per encoder frame (8: 80 ms).
    pub subsampling: usize,
    /// Version of the Core ML models' signatures; this crate runs
    /// [`super::COREML_VERSION`].
    pub coreml_version: u32,
    pub dims: Dims,
    /// Token id of blank (`dims.vocab_size`).
    pub blank: u32,
    /// Emissions at one frame before decoding is forced forward.
    pub max_symbols: u32,
    /// Encoder frames of the joint per decoder call.
    pub decoder_frames: usize,
    /// Encoder attention context `[left, right]` in encoder frames (chunks of right + 1).
    pub attention_context: [usize; 2],
    /// Mel frames before a window that its causal subsampling needs.
    pub mel_cache: usize,
    /// Virtual mel frames before the first window.
    pub lead: usize,
    /// Subsampled frames of the mel cache (or lead) a window drops.
    pub drop: usize,
    /// Encoder window sizes (encoder frames), ascending: the functions `window_<N>`.
    pub windows: Vec<usize>,
    /// Language (bare code, locale or `auto`) -> prompt slot.
    pub prompts: HashMap<String, usize>,
    /// Token id (as a string) -> language code of the language tags the model emits.
    pub language_tags: HashMap<String, String>,
    /// ISO 639-1 codes ready for transcription.
    pub languages: Vec<String>,
    /// Punctuation characters of the vocabulary.
    pub punctuation: Vec<String>,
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
    pub pred_hidden: usize,
    pub pred_layers: usize,
    pub joint_hidden: usize,
    pub vocab_size: usize,
    pub num_prompts: usize,
    pub prompt_hidden: usize,
}

impl Config {
    /// Samples per encoder frame (1,280: 80 ms).
    pub fn frame_samples(&self) -> usize {
        self.hop_length * self.subsampling
    }

    /// Mel frames of a window of `size` encoder frames (with the mel cache or lead).
    pub fn mel_frames(&self, size: usize) -> usize {
        self.subsampling * size + self.mel_cache
    }

    /// Audio samples of a window's frontend input: the mel frames' STFT windows and one
    /// sample before them for the pre-emphasis.
    pub fn audio_samples(&self, size: usize) -> usize {
        self.hop_length * (self.mel_frames(size) - 1) + self.n_fft + 1
    }

    /// The windows that encode `samples` audio (see [`Window`]): the smallest size that
    /// holds the remaining frames, else the largest. The first window's slice has `lead`
    /// virtual frames and its first `8 N - 7` mel frames; every later one has the
    /// `mel_cache` frames before its `8 N` new ones. Their kept frames add up to NeMo's
    /// encoded length ([`subsampled`] of the feature frames).
    pub fn windows(&self, samples: usize) -> Vec<Window> {
        let mel = samples / self.hop_length; // NeMo's valid feature frames
        if mel == 0 || self.windows.is_empty() {
            return Vec::new();
        }
        let total = subsampled(mel);
        let largest = *self.windows.last().expect("checked above");
        let mut out: Vec<Window> = Vec::new();
        let (mut produced, mut position) = (0usize, 0isize);
        while produced < total {
            let size = self
                .windows
                .iter()
                .copied()
                .find(|&s| s >= total - produced)
                .unwrap_or(largest);
            let frames = self.mel_frames(size);
            let first = out.is_empty();
            let start = if first {
                -(self.lead as isize)
            } else {
                position - self.mel_cache as isize
            };
            let new = if first {
                frames - self.lead
            } else {
                self.subsampling * size
            };
            let mel_valid = ((start + frames as isize).min(mel as isize) - start) as usize;
            let valid = size.min(subsampled(mel_valid).saturating_sub(self.drop));
            out.push(Window {
                size,
                start,
                lead: if first { self.lead } else { 0 },
                mel_valid,
                valid,
            });
            produced += valid;
            position += new as isize;
        }
        out
    }
}

/// One encoder window: `size` encoder frames (the function `window_<size>`), the mel frames
/// of its slice from `start` (global index, negative before the audio), `lead` virtual
/// frames (in the first window), `mel_valid` valid mel frames from the slice start, and
/// `valid` encoder frames kept.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window {
    pub size: usize,
    pub start: isize,
    pub lead: usize,
    pub mel_valid: usize,
    pub valid: usize,
}

impl Window {
    /// Global index of the slice's first sample: one sample of pre-emphasis context before
    /// the first frame's (centered) STFT window.
    pub fn sample_start(&self, config: &Config) -> isize {
        config.hop_length as isize * self.start - (config.n_fft / 2) as isize - 1
    }

    /// The frontend input: the slice of `samples`, zero outside the audio.
    pub fn audio(&self, samples: &[f32], config: &Config) -> Vec<f32> {
        let n = config.audio_samples(self.size);
        let mut out = vec![0f32; n];
        let lo = self.sample_start(config);
        let a = lo.max(0);
        let b = (lo + n as isize).min(samples.len() as isize);
        if b > a {
            out[(a - lo) as usize..(b - lo) as usize]
                .copy_from_slice(&samples[a as usize..b as usize]);
        }
        out
    }

    /// Slice index where the audio ends.
    pub fn end(&self, samples: usize, config: &Config) -> isize {
        samples as isize - self.sample_start(config)
    }
}

/// Encoder frames of `frames` mel frames: three causal stride-2 stages (NeMo's
/// `calc_length` with padding 3, kernel 3), each `floor(n / 2) + 1`.
pub fn subsampled(mut frames: usize) -> usize {
    for _ in 0..3 {
        frames = frames / 2 + 1;
    }
    frames
}
