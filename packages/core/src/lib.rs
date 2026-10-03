//! Speech-to-text task definition shared by every model implementation.
//!
//! A [`Transcriber`] turns mono PCM [`Audio`] into a [`Transcript`]; a
//! [`StreamingTranscriber`] transcribes audio as it arrives ([`stream`]). Implementations are
//! platform- and model-specific (e.g. `transcribe-model-darwin` runs Whisper on Core ML); apps
//! depend on this crate and pick an implementation at build time.

use std::time::Duration;

pub mod stream;

pub use stream::{
    DEFAULT_RETRANSCRIBE_INTERVAL, Retranscribe, StreamOptions, StreamUpdate, StreamingTranscriber,
    TranscriptionStream,
};

/// Mono PCM audio with samples in `[-1.0, 1.0]`.
#[derive(Clone, Copy, Debug)]
pub struct Audio<'a> {
    samples: &'a [f32],
    sample_rate: u32,
}

impl<'a> Audio<'a> {
    pub fn new(samples: &'a [f32], sample_rate: u32) -> Self {
        Self {
            samples,
            sample_rate,
        }
    }

    pub fn samples(&self) -> &'a [f32] {
        self.samples
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    pub fn duration(&self) -> Duration {
        Duration::from_secs_f64(self.samples.len() as f64 / f64::from(self.sample_rate.max(1)))
    }

    /// Fails with [`AudioError::SampleRate`] unless the audio has `expected` sample rate.
    pub fn require_sample_rate(&self, expected: u32) -> Result<(), AudioError> {
        if self.sample_rate == expected {
            Ok(())
        } else {
            Err(AudioError::SampleRate {
                expected,
                actual: self.sample_rate,
            })
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum AudioError {
    #[error("expected {expected} Hz audio, got {actual} Hz (resample before transcribing)")]
    SampleRate { expected: u32, actual: u32 },
}

/// What to produce from speech.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Task {
    /// Text in the spoken language.
    #[default]
    Transcribe,
    /// English translation of the speech.
    Translate,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TranscribeOptions {
    /// Spoken language as an ISO 639-1 code (`"en"`); `None` detects it if the model can.
    pub language: Option<String>,
    pub task: Task,
    /// Upper bound on generated tokens per decoding window (the model's own limit if
    /// `None`).
    pub max_tokens_per_segment: Option<usize>,
    /// Segment the transcript at the model's timestamps (default). Without, segments are
    /// the model's fixed input windows, if it has any.
    pub timestamps: bool,
}

impl Default for TranscribeOptions {
    fn default() -> Self {
        Self {
            language: None,
            task: Task::default(),
            max_tokens_per_segment: None,
            timestamps: true,
        }
    }
}

/// A contiguous span of the transcript.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Segment {
    pub start: Duration,
    pub end: Duration,
    pub text: String,
    /// Model-specific token ids that produced `text`.
    pub tokens: Vec<u32>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Transcript {
    pub text: String,
    /// Language the text is in (detected or requested), if known.
    pub language: Option<String>,
    pub segments: Vec<Segment>,
}

impl Transcript {
    /// Builds a transcript from segments, joining their text with spaces.
    pub fn from_segments(segments: Vec<Segment>, language: Option<String>) -> Self {
        let text = segments
            .iter()
            .map(|s| s.text.trim())
            .filter(|t| !t.is_empty())
            .collect::<Vec<_>>()
            .join(" ");
        Self {
            text,
            language,
            segments,
        }
    }
}

/// Static description of a loaded model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelInfo {
    /// Human-readable model name, e.g. `whisper-tiny.en`.
    pub name: String,
    /// Sample rate [`Transcriber::transcribe`] expects.
    pub sample_rate: u32,
    /// Supported spoken languages (ISO 639-1); a single entry for monolingual models.
    pub languages: Vec<String>,
    /// Whether [`Task::Translate`] is supported.
    pub translate: bool,
}

/// Speech-to-text model.
///
/// `transcribe` takes `&mut self`: implementations may keep device state between calls.
pub trait Transcriber {
    type Error: std::error::Error + Send + Sync + 'static;

    fn info(&self) -> &ModelInfo;

    fn transcribe(
        &mut self,
        audio: Audio<'_>,
        options: &TranscribeOptions,
    ) -> Result<Transcript, Self::Error>;

    /// Readies the model to transcribe about `duration` of audio soon: call it when
    /// recording starts and every few seconds as the recording grows. Processors slow down
    /// within seconds of idling, and an implementation may run its models on silence of
    /// that length to wake them; the next transcriptions are faster, the transcripts the
    /// same. Does nothing by default.
    fn prepare(&mut self, duration: Duration) -> Result<(), Self::Error> {
        let _ = duration;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audio_duration_and_rate() {
        let samples = vec![0.0; 8000];
        let audio = Audio::new(&samples, 16_000);
        assert_eq!(audio.duration(), Duration::from_millis(500));
        assert!(audio.require_sample_rate(16_000).is_ok());
        assert_eq!(
            audio.require_sample_rate(44_100),
            Err(AudioError::SampleRate {
                expected: 44_100,
                actual: 16_000
            })
        );
    }

    #[test]
    fn transcript_joins_trimmed_segments() {
        let segment = |text: &str| Segment {
            text: text.into(),
            ..Segment::default()
        };
        let transcript = Transcript::from_segments(
            vec![segment(" Hello"), segment("  "), segment(" world. ")],
            Some("en".into()),
        );
        assert_eq!(transcript.text, "Hello world.");
        assert_eq!(transcript.segments.len(), 3);
    }
}
