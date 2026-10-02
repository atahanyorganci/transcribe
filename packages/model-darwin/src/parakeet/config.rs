//! The `config.json` of a Parakeet TDT package, written by `transcribe-export parakeet`
//! (`transcribe_models.parakeet`).

use serde::Deserialize;

#[derive(Clone, Debug, Deserialize)]
pub struct Config {
    pub sample_rate: u32,
    /// Samples per feature frame (10 ms).
    pub hop_length: usize,
    /// Feature frames per encoder frame (8: 80 ms).
    pub subsampling: usize,
    /// Version of the Core ML models' signatures; this crate runs
    /// [`super::COREML_VERSION`].
    pub coreml_version: u32,
    pub dims: Dims,
    /// Token id of blank (`dims.vocab_size`).
    pub blank: u32,
    /// Durations (encoder frames) the joint predicts, by index.
    pub durations: Vec<u32>,
    /// Emissions at one frame before decoding is forced forward.
    pub max_symbols: u32,
    /// Encoder input lengths (samples) the package has, ascending (15 and 30 s).
    pub audio_buckets: Vec<usize>,
    /// Overlap (samples) between consecutive chunks of long audio.
    pub chunk_overlap: usize,
    /// ISO 639-1 codes the model was trained on.
    pub languages: Vec<String>,
    /// Punctuation characters of the vocabulary (NeMo's `supported_punctuation`).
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
    pub num_durations: usize,
}

impl Config {
    /// Samples per encoder frame (1,280: 80 ms).
    pub fn frame_samples(&self) -> usize {
        self.hop_length * self.subsampling
    }
}
