//! Types shared by the models of this crate.

use std::time::{Duration, Instant};

/// Where the time of the last [`transcribe_core::Transcriber::transcribe`] call went.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// Encoder calls: Whisper's windows, Parakeet's chunks.
    pub windows: usize,
    /// Front-end time (audio to features), all windows.
    pub frontend: Duration,
    /// Encoder time (features to encoder output, handed to the decoder), all windows.
    pub encode: Duration,
    /// Decoding time (language detection, prompts, token steps), all windows.
    pub decode: Duration,
    /// Decoder predictions (prompt steps and language detection included).
    pub decoder_calls: usize,
    /// Time spent in decoder predictions, part of `decode`; the rest of `decode` is the
    /// host's work between them.
    pub decoder: Duration,
    /// Generated tokens (without prompts and end-of-text).
    pub tokens: usize,
}

impl Stats {
    /// Adds `other`'s counts and times.
    pub fn add(&mut self, other: &Stats) {
        self.windows += other.windows;
        self.frontend += other.frontend;
        self.encode += other.encode;
        self.decode += other.decode;
        self.decoder_calls += other.decoder_calls;
        self.decoder += other.decoder;
        self.tokens += other.tokens;
    }

    /// Runs one decoder prediction `f`, counting it and its time.
    pub(crate) fn decoder_call<T>(&mut self, f: impl FnOnce() -> T) -> T {
        let start = Instant::now();
        let out = f();
        self.decoder += start.elapsed();
        self.decoder_calls += 1;
        out
    }
}
