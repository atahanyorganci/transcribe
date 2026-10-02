//! The `config.json` of a Nemotron package, written by `transcribe-export nemotron`
//! (`transcribe_models.nemotron`), and the window plans of its encoder.

use std::{collections::HashMap, time::Duration};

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
    /// Encoder attention context `[left, right]` of offline windows, in encoder frames
    /// (chunks of right + 1).
    pub attention_context: [usize; 2],
    /// Mel frames before a window that its causal subsampling needs.
    pub mel_cache: usize,
    /// Virtual mel frames before the first window.
    pub lead: usize,
    /// Subsampled frames of the mel cache (or lead) a window drops.
    pub drop: usize,
    /// Offline encoder window sizes (encoder frames), ascending: the functions
    /// `window_<N>_chunk_<C>` with the offline chunk.
    pub windows: Vec<usize>,
    /// Right attention contexts a stream can use, ascending: the functions
    /// `window_<C>_chunk_<C>`, C = right + 1.
    pub streams: Vec<usize>,
    /// The right context of a stream without a latency.
    pub stream_default: usize,
    /// Language (bare code, locale or `auto`) -> prompt slot; empty without a prompt.
    pub prompts: HashMap<String, usize>,
    /// Token id (as a string) -> language code of the language tags the model emits.
    pub language_tags: HashMap<String, String>,
    /// Token id of `<EOU>` (end of utterance), if the model emits one.
    pub eou: Option<u32>,
    /// Token id of `<EOB>` (end of a backchannel), if the model emits one.
    pub eob: Option<u32>,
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

    /// The offline windows of `samples` audio (without restarts): their kept frames add up
    /// to NeMo's encoded length ([`subsampled`] of the feature frames).
    pub fn windows(&self, samples: usize) -> Vec<Window> {
        let mut planner = Planner::offline(self);
        std::iter::from_fn(|| planner.next(self, samples, true)).collect()
    }

    /// The right context of a stream with `latency`: the one whose chunk (right + 1 frames
    /// of 80 ms) is closest, in whole samples, the shorter on ties; `None`: the default.
    pub fn stream_context(&self, latency: Option<Duration>) -> usize {
        let Some(latency) = latency else {
            return self.stream_default;
        };
        let target = (latency.as_secs_f64() * f64::from(self.sample_rate)).round() as i64;
        let frame = self.frame_samples() as i64;
        self.streams
            .iter()
            .copied()
            .min_by_key(|&right| (((right as i64 + 1) * frame - target).abs(), right))
            .unwrap_or(self.stream_default)
    }

    /// Token ids that end an utterance (`<EOU>`, `<EOB>`).
    pub fn boundaries(&self) -> Vec<u32> {
        self.eou.into_iter().chain(self.eob).collect()
    }
}

/// One encoder window: `size` encoder frames from encoder frame `frame` with attention
/// chunks of `chunk` frames (the function `window_<size>_chunk_<chunk>`), `cached` frames of
/// attention cache before it (0: the encoder ignores its caches), the mel frames of its
/// slice from `start` (global index, negative before the audio), `lead` virtual frames (the
/// slice's frames before the audio), `mel_valid` valid mel frames from the slice start, and
/// `valid` encoder frames kept.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window {
    pub size: usize,
    pub chunk: usize,
    pub frame: usize,
    pub cached: usize,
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

    /// Global index after the slice's last sample (the last frame's STFT window).
    pub fn sample_end(&self, config: &Config) -> isize {
        self.sample_start(config) + config.audio_samples(self.size) as isize
    }

    /// The frontend input: the slice of the audio, zero outside it; `samples` holds the
    /// audio from global sample `offset` on.
    pub fn audio(&self, samples: &[f32], offset: usize, config: &Config) -> Vec<f32> {
        let n = config.audio_samples(self.size);
        let mut out = vec![0f32; n];
        let lo = self.sample_start(config);
        let a = lo.max(offset as isize);
        let b = (lo + n as isize).min((offset + samples.len()) as isize);
        if b > a {
            out[(a - lo) as usize..(b - lo) as usize]
                .copy_from_slice(&samples[a as usize - offset..b as usize - offset]);
        }
        out
    }

    /// Slice index where the audio (`samples` long) ends.
    pub fn end(&self, samples: usize, config: &Config) -> isize {
        samples as isize - self.sample_start(config)
    }
}

/// Plans encoder windows, one at a time, over audio that may still be growing: windows of
/// `sizes` encoder frames (attention chunks of `chunk`). The first window's slice has
/// `lead` virtual frames (before the audio) and its first `8 N - 7` mel frames; every later
/// one has the `mel_cache` frames before its `8 N` new ones (some of them before the audio
/// while windows are smaller than 2 frames). The encoder's caches restart at
/// [`Planner::restart`].
#[derive(Clone, Debug)]
pub struct Planner {
    sizes: Vec<usize>,
    chunk: usize,
    /// Next new mel frame.
    position: isize,
    /// Encoder frames kept.
    produced: usize,
    /// Encoder frame where the caches start.
    utterance: usize,
    first: bool,
}

impl Planner {
    pub fn new(sizes: Vec<usize>, chunk: usize) -> Self {
        Self {
            sizes,
            chunk,
            position: 0,
            produced: 0,
            utterance: 0,
            first: true,
        }
    }

    /// Offline windows: [`Config::windows`] sizes with the offline attention context.
    pub fn offline(config: &Config) -> Self {
        Self::new(config.windows.clone(), config.attention_context[1] + 1)
    }

    /// A stream's windows: one chunk of `chunk` frames each.
    pub fn stream(chunk: usize) -> Self {
        Self::new(vec![chunk], chunk)
    }

    pub fn chunk(&self) -> usize {
        self.chunk
    }

    /// The next window of `samples` audio, if any: while the audio goes on (not `ended`), a
    /// window of the largest size whose audio has arrived (its last STFT window whole); once
    /// it ended, the smallest size that holds the remaining frames, else the largest, valid
    /// up to NeMo's encoded length of the audio.
    pub fn next(&mut self, config: &Config, samples: usize, ended: bool) -> Option<Window> {
        let largest = *self.sizes.last()?;
        let mel = samples / config.hop_length; // NeMo's valid feature frames
        let size = if ended {
            let total = if mel > 0 { subsampled(mel) } else { 0 };
            if self.produced >= total {
                return None;
            }
            self.sizes
                .iter()
                .copied()
                .find(|&s| s >= total - self.produced)
                .unwrap_or(largest)
        } else {
            largest
        };
        let frames = config.mel_frames(size);
        let start = if self.first {
            -(config.lead as isize)
        } else {
            self.position - config.mel_cache as isize
        };
        let (mel_valid, valid) = if ended {
            let mel_valid = ((start + frames as isize).min(mel as isize) - start) as usize;
            (
                mel_valid,
                size.min(subsampled(mel_valid).saturating_sub(config.drop)),
            )
        } else {
            (frames, size)
        };
        let window = Window {
            size,
            chunk: self.chunk,
            frame: self.produced,
            cached: config.attention_context[0].min(self.produced - self.utterance),
            start,
            lead: (-start).max(0) as usize,
            mel_valid,
            valid,
        };
        if !ended && window.sample_end(config) > samples as isize {
            return None;
        }
        self.position += if self.first {
            (frames - config.lead) as isize
        } else {
            (config.subsampling * size) as isize
        };
        self.produced += valid;
        self.first = false;
        Some(window)
    }

    /// The next window starts at encoder frame `frame` (> 0, at most the frames planned)
    /// with empty caches.
    pub fn restart(&mut self, config: &Config, frame: usize) {
        self.position = (config.subsampling * frame) as isize
            - (config.lead as isize - config.mel_cache as isize);
        self.produced = frame;
        self.utterance = frame;
        self.first = false;
    }

    /// Global index of the next window's first sample: audio before it is no longer read.
    pub fn next_sample(&self, config: &Config) -> isize {
        let start = if self.first {
            -(config.lead as isize)
        } else {
            self.position - config.mel_cache as isize
        };
        config.hop_length as isize * start - (config.n_fft / 2) as isize - 1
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
