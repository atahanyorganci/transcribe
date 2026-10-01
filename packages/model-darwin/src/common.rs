//! Types shared by the models of this crate.

use std::time::Duration;

/// Default MLX buffer-cache limit set when a model loads (`cache_limit` options), decision
/// `DARWIN-0002`.
pub const DEFAULT_CACHE_LIMIT: usize = 128 << 20;

/// Where the time of the last [`transcribe_core::Transcriber::transcribe`] call went.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// Encoder calls: Whisper's windows, Parakeet's chunks.
    pub windows: usize,
    /// Encoder time (front end included), all windows.
    pub encode: Duration,
    /// Decoding time (language detection, prompts, token steps), all windows.
    pub decode: Duration,
    /// Generated tokens (without prompts and end-of-text).
    pub tokens: usize,
    /// Highest MLX active memory (bytes) while encoding a window, weights included; with
    /// `track_memory`, else 0.
    pub encoder_peak_memory: usize,
    /// Highest MLX active memory (bytes) while decoding a window; with `track_memory`,
    /// else 0.
    pub decoder_peak_memory: usize,
}
