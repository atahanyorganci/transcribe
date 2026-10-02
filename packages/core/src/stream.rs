//! Streaming transcription (decision `REC-0012`): a pull-based session that takes audio as it
//! arrives and returns what changed.
//!
//! [`StreamingTranscriber::stream`] starts a [`TranscriptionStream`], which borrows the model
//! mutably (a model keeps device state, so it runs one stream at a time).
//! [`TranscriptionStream::push`] appends audio and returns a [`StreamUpdate`]: segments that
//! became final (`committed`, never repeated or revised) and the segments after them that may
//! still change (`tentative`, which replace the previous update's).
//! [`TranscriptionStream::finish`] decodes the rest and returns the whole transcript.
//!
//! Streaming models implement the traits natively. Offline models stream through
//! [`Retranscribe`], which re-transcribes the audio after the last commit and commits what two
//! consecutive passes agree on.

use std::time::Duration;

use crate::{Audio, AudioError, Segment, TranscribeOptions, Transcriber, Transcript};

/// Options of a stream.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StreamOptions {
    /// What to transcribe: language, task, and so on.
    pub transcribe: TranscribeOptions,
    /// How far text may lag the audio; each model uses the closest latency it supports (for
    /// [`Retranscribe`], the interval between passes). `None`: the model's default.
    pub latency: Option<Duration>,
}

/// What a [`TranscriptionStream::push`] changed.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StreamUpdate {
    /// Segments that became final since the last update, in order. A committed segment is
    /// never repeated or revised; times are from the start of the stream.
    pub committed: Vec<Segment>,
    /// The segments after everything committed, which may still change. They replace the
    /// previous update's tentative segments.
    pub tentative: Vec<Segment>,
    /// The speaker finished an utterance (models that detect it); the utterance's last
    /// segment is the last of `committed`.
    pub end_of_utterance: bool,
    /// The language of the text, once known (requested or detected).
    pub language: Option<String>,
}

/// An ongoing transcription of audio that arrives in pieces.
pub trait TranscriptionStream {
    type Error: std::error::Error + Send + Sync + 'static;

    /// Appends `audio` (any length, at the model's sample rate) and runs the model on as much
    /// of it as it can.
    fn push(&mut self, audio: Audio<'_>) -> Result<StreamUpdate, Self::Error>;

    /// Ends the stream: decodes the audio that is left and returns the whole transcript (the
    /// committed segments and the final form of the rest).
    fn finish(self) -> Result<Transcript, Self::Error>;
}

/// A model that transcribes audio as it arrives.
pub trait StreamingTranscriber: Transcriber {
    type Stream<'a>: TranscriptionStream<Error = Self::Error>
    where
        Self: 'a;

    /// Starts a stream; it borrows the model until it is finished or dropped.
    fn stream(&mut self, options: &StreamOptions) -> Result<Self::Stream<'_>, Self::Error>;
}

/// Interval between passes of [`Retranscribe`] when [`StreamOptions::latency`] is `None`.
pub const DEFAULT_RETRANSCRIBE_INTERVAL: Duration = Duration::from_secs(1);

/// A stream over an offline [`Transcriber`]: re-transcribes the audio after the last commit,
/// at most once per [`StreamOptions::latency`] of new audio (default
/// [`DEFAULT_RETRANSCRIBE_INTERVAL`]), with timestamps.
///
/// A pass's segments are tentative. A segment is committed when the next pass agrees on it
/// (the same trimmed text at the same position: LocalAgreement-2, as whisper_streaming) and it
/// is not that pass's last segment, which audio still to come may extend. Committed audio is
/// dropped, so passes stay short. Models without timestamps (one segment per window) commit
/// once they produce more than one segment. A pass is clipped to its audio: segments that
/// start at its end are dropped and ends past it are clamped (Whisper can time text in the
/// padding of a short window).
///
/// Its errors are the model's (audio at the wrong sample rate is the model's
/// [`AudioError`]), so it can be a model's [`StreamingTranscriber::Stream`].
pub struct Retranscribe<'a, T: Transcriber> {
    model: &'a mut T,
    options: TranscribeOptions,
    rate: u32,
    interval: usize,
    /// Audio after the committed part, and its first sample's index in the stream.
    buffer: Vec<f32>,
    start: usize,
    /// Samples pushed since the last pass.
    pending: usize,
    /// The last pass's segments after the committed ones (stream times).
    tentative: Vec<Segment>,
    committed: Vec<Segment>,
    language: Option<String>,
}

impl<'a, T: Transcriber> Retranscribe<'a, T> {
    pub fn new(model: &'a mut T, options: &StreamOptions) -> Self {
        let rate = model.info().sample_rate;
        let latency = options.latency.unwrap_or(DEFAULT_RETRANSCRIBE_INTERVAL);
        Self {
            options: TranscribeOptions {
                timestamps: true,
                ..options.transcribe.clone()
            },
            interval: ((latency.as_secs_f64() * f64::from(rate)) as usize).max(1),
            rate,
            model,
            buffer: Vec::new(),
            start: 0,
            pending: 0,
            tentative: Vec::new(),
            committed: Vec::new(),
            language: options.transcribe.language.clone(),
        }
    }

    /// Transcribes the buffer; segments in stream times.
    fn pass(&mut self) -> Result<Vec<Segment>, T::Error> {
        self.pending = 0;
        if self.buffer.is_empty() {
            return Ok(Vec::new());
        }
        let transcript = self
            .model
            .transcribe(Audio::new(&self.buffer, self.rate), &self.options)?;
        if transcript.language.is_some() {
            self.language = transcript.language;
        }
        let offset = Duration::from_secs_f64(self.start as f64 / f64::from(self.rate));
        let length = Duration::from_secs_f64(self.buffer.len() as f64 / f64::from(self.rate));
        Ok(transcript
            .segments
            .into_iter()
            .filter(|segment| segment.start < length)
            .map(|segment| Segment {
                start: segment.start + offset,
                end: segment.end.min(length) + offset,
                ..segment
            })
            .collect())
    }
}

impl<T: Transcriber> std::fmt::Debug for Retranscribe<'_, T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Retranscribe")
            .field("model", &self.model.info().name)
            .field("interval", &self.interval)
            .field("start", &self.start)
            .field("buffered", &self.buffer.len())
            .field("committed", &self.committed.len())
            .finish_non_exhaustive()
    }
}

impl<T: Transcriber> TranscriptionStream for Retranscribe<'_, T>
where
    T::Error: From<AudioError>,
{
    type Error = T::Error;

    fn push(&mut self, audio: Audio<'_>) -> Result<StreamUpdate, Self::Error> {
        audio.require_sample_rate(self.rate)?;
        self.buffer.extend_from_slice(audio.samples());
        self.pending += audio.samples().len();
        let mut update = StreamUpdate::default();
        if self.pending >= self.interval {
            let segments = self.pass()?;
            // Agreement with the previous pass, never including this pass's last segment.
            let agreed = segments
                .iter()
                .zip(&self.tentative)
                .take(segments.len().saturating_sub(1))
                .take_while(|(new, old)| new.text.trim() == old.text.trim())
                .count();
            let mut segments = segments;
            let tentative = segments.split_off(agreed);
            if let Some(last) = segments.last() {
                let end = (last.end.as_secs_f64() * f64::from(self.rate)).round() as usize;
                let cut = end.saturating_sub(self.start).min(self.buffer.len());
                self.buffer.drain(..cut);
                self.start += cut;
            }
            self.committed.extend(segments.iter().cloned());
            update.committed = segments;
            self.tentative = tentative;
        }
        update.tentative = self.tentative.clone();
        update.language = self.language.clone();
        Ok(update)
    }

    fn finish(mut self) -> Result<Transcript, Self::Error> {
        if self.pending > 0 || !self.tentative.is_empty() {
            let segments = self.pass()?;
            self.committed.extend(segments);
        }
        Ok(Transcript::from_segments(self.committed, self.language))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ModelInfo, Task};

    const RATE: u32 = 1_000;
    const WORD: usize = 500; // samples per word block

    /// A scripted model: audio is a sequence of 0.5 s blocks whose (constant) value names a
    /// word; a trailing partial block of at least half a block is guessed as `?`. Every word
    /// is a segment.
    struct Words {
        info: ModelInfo,
        passes: usize,
        /// Also time a segment in the padding after the audio, and extend the last past it
        /// (as Whisper can).
        overshoot: bool,
    }

    #[derive(Debug, thiserror::Error)]
    #[error(transparent)]
    struct WordsError(#[from] AudioError);

    impl Transcriber for Words {
        type Error = WordsError;

        fn info(&self) -> &ModelInfo {
            &self.info
        }

        fn transcribe(
            &mut self,
            audio: Audio<'_>,
            options: &TranscribeOptions,
        ) -> Result<Transcript, WordsError> {
            assert!(options.timestamps);
            self.passes += 1;
            let samples = audio.samples();
            let mut segments = Vec::new();
            for (k, block) in samples.chunks(WORD).enumerate() {
                let start = Duration::from_millis((k * WORD) as u64);
                let text = if block.len() == WORD {
                    format!("w{}", (block[0] * 100.0).round() as u32)
                } else if block.len() >= WORD / 2 {
                    "?".to_owned()
                } else {
                    continue;
                };
                segments.push(Segment {
                    start,
                    end: start + Duration::from_millis(block.len() as u64),
                    text,
                    tokens: vec![],
                });
            }
            if self.overshoot {
                let end = Duration::from_millis(samples.len() as u64);
                if let Some(last) = segments.last_mut() {
                    last.end += Duration::from_secs(2);
                }
                segments.push(Segment {
                    start: end,
                    end: end + Duration::from_secs(5),
                    text: "ghost".into(),
                    tokens: vec![],
                });
            }
            Ok(Transcript::from_segments(
                segments,
                options.language.clone(),
            ))
        }
    }

    fn model() -> Words {
        Words {
            info: ModelInfo {
                name: "words".into(),
                sample_rate: RATE,
                languages: vec!["en".into()],
                translate: false,
            },
            passes: 0,
            overshoot: false,
        }
    }

    fn audio(words: usize) -> Vec<f32> {
        (0..words * WORD)
            .map(|i| ((i / WORD) + 1) as f32 / 100.0)
            .collect()
    }

    #[test]
    fn commits_agreed_segments_once_and_finishes_with_all() {
        let mut model = model();
        let samples = audio(12);
        let options = StreamOptions {
            transcribe: TranscribeOptions {
                language: Some("en".into()),
                task: Task::Transcribe,
                ..TranscribeOptions::default()
            },
            latency: Some(Duration::from_millis(400)),
        };
        let mut stream = Retranscribe::new(&mut model, &options);
        let mut committed: Vec<Segment> = Vec::new();
        let mut last_tentative = Vec::new();
        for piece in samples.chunks(123) {
            let update = stream.push(Audio::new(piece, RATE)).unwrap();
            // Committed segments continue where the last ones ended, in stream time.
            for segment in &update.committed {
                assert!(
                    committed
                        .last()
                        .is_none_or(|last| last.end <= segment.start)
                );
            }
            committed.extend(update.committed);
            if let (Some(first), Some(last)) = (update.tentative.first(), committed.last()) {
                assert!(first.start >= last.end);
            }
            assert_eq!(update.language.as_deref(), Some("en"));
            last_tentative = update.tentative;
        }
        assert!(!committed.is_empty() && !last_tentative.is_empty());
        // Nothing committed is ever a guess or repeated.
        let texts: Vec<&str> = committed.iter().map(|s| s.text.as_str()).collect();
        let expected: Vec<String> = (1..=12).map(|k| format!("w{k}")).collect();
        assert_eq!(texts, expected[..texts.len()]);
        let transcript = stream.finish().unwrap();
        assert_eq!(transcript.text, expected.join(" "));
        assert_eq!(transcript.segments.len(), 12);
        assert_eq!(transcript.segments[11].end, Duration::from_secs(6));
        // Passes ran on the uncommitted tail only (about one per 400 ms of audio).
        assert!(model.passes >= 12 && model.passes <= 17, "{}", model.passes);
    }

    #[test]
    fn clips_passes_to_their_audio() {
        let mut model = Words {
            overshoot: true,
            ..model()
        };
        let samples = audio(6);
        let mut stream = Retranscribe::new(&mut model, &StreamOptions::default());
        for piece in samples.chunks(250) {
            let update = stream.push(Audio::new(piece, RATE)).unwrap();
            for segment in update.committed.iter().chain(&update.tentative) {
                assert_ne!(segment.text, "ghost");
                assert!(segment.end <= Duration::from_secs(3));
            }
        }
        let transcript = stream.finish().unwrap();
        assert_eq!(transcript.text, "w1 w2 w3 w4 w5 w6");
        assert_eq!(transcript.segments[5].end, Duration::from_secs(3));
    }

    #[test]
    fn waits_for_the_interval_and_checks_the_sample_rate() {
        let mut model = model();
        let mut stream = Retranscribe::new(&mut model, &StreamOptions::default());
        let samples = audio(1);
        let update = stream.push(Audio::new(&samples[..200], RATE)).unwrap();
        assert_eq!(update, StreamUpdate::default()); // less than the 1 s interval: no pass
        let wrong = stream.push(Audio::new(&samples, 16_000));
        assert!(matches!(
            wrong,
            Err(WordsError(AudioError::SampleRate { .. }))
        ));
        let transcript = stream.finish().unwrap();
        assert_eq!(transcript.text, ""); // 200 samples are less than half a word
        assert_eq!(model.passes, 1);
    }
}
