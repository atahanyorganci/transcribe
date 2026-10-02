//! Types shared by the models of this crate.

use std::time::Duration;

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
}
