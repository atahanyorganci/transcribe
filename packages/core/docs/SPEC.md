# `transcribe-core` - Platform-independent speech-to-text contract

The types and the traits an application programs against, independent of the model, the
runtime and the platform. Applications depend on `transcribe-core` for the API and pick an
implementation (such as `transcribe-model-darwin` on Apple silicon) at build time. The crate
has no dependencies besides `thiserror`.

## Services

### `Transcriber`

Offline speech-to-text over a whole buffer of audio. It abstracts over the model family
(Whisper, the Parakeet transducers), the runtime (Core ML on Apple silicon) and the device.

- **`info() -> &ModelInfo`:** what the loaded model accepts:
  - `name`, e.g. `whisper-large-v3-turbo`;
  - `sample_rate`: the only rate `transcribe` accepts;
  - `languages`: ISO 639-1 codes, one entry for monolingual models;
  - `translate`: whether `Task::Translate` is supported.
- **`transcribe(&mut self, Audio, &TranscribeOptions) -> Result<Transcript, Self::Error>`:**
  - `&mut self`: implementations may keep device state between calls. Implementations are
    expected to be `Send + Sync` handles.
  - **Input:** `Audio`, mono PCM samples in `[-1.0, 1.0]` with their sample rate. Audio at
    another rate than `info().sample_rate` is an error (`AudioError::SampleRate`); callers
    resample. Empty audio gives an empty transcript.
  - **Options (`TranscribeOptions`):**
    - `language`: ISO 639-1 code, or `None` to detect it if the model can. A code outside
      `info().languages` is an error.
    - `task`: `Transcribe` (text in the spoken language, default) or `Translate`
      (English text).
    - `max_tokens_per_segment`: upper bound on generated tokens per decoding window; the
      model's limit if `None`.
    - `timestamps` (default `true`): segments follow the model's timestamps. Without,
      segments are the model's fixed input windows, if it has any.
  - **Output (`Transcript`):**
    - `segments`: `Segment { start, end, text, tokens }` in order, not overlapping, inside
      the audio; `tokens` are model-specific ids;
    - `text`: the segments' trimmed texts joined with spaces;
    - `language`: the language the text is in (requested or detected), if known.
  - **Errors:** each implementation has its own error type (`Transcriber::Error`).
- **`prepare(&mut self, duration: Duration) -> Result<(), Self::Error>`:** a hint that a
  transcription of about `duration` of audio is coming (an app calls it when recording
  starts and every few seconds as the recording grows): implementations may load the
  models for that length and run them on silence, so that the processors, which slow down
  within seconds of idling, are awake ([REC-0027](../../../docs/decisions/REC-0027-prepare.md));
  `transcribe-model-darwin` loads input lengths there ([DARWIN-0004](../../model-darwin/docs/decisions/DARWIN-0004-lazy-functions.md)).
  It never changes a transcript; the default does nothing.

### `StreamingTranscriber`

Transcription of audio as it arrives
([REC-0012](../../../docs/decisions/REC-0012-streaming-api.md)): a `Transcriber` that can
start a stream.

- **`stream(&mut self, &StreamOptions) -> Result<Self::Stream<'_>, Self::Error>`:** the
  stream borrows the model mutably until it is finished or dropped, so a model runs one
  stream at a time. `StreamOptions` holds the `TranscribeOptions` and a `latency` target;
  each model uses the closest latency it supports (`None`: its default).
- **`TranscriptionStream::push(&mut self, Audio) -> Result<StreamUpdate, Self::Error>`:**
  appends audio of any length at the model's sample rate (another rate is an error) and runs
  the model on as much of it as it can. Call it from a worker thread fed by the audio
  callback: it runs the model. The `StreamUpdate`:
  - `committed`: segments that became final since the last update, in order. A committed
    segment is never repeated or revised; times are from the start of the stream.
  - `tentative`: the segments after everything committed, which may still change; they
    replace the previous update's. A display shows the committed segments, then these.
  - `end_of_utterance`: the speaker finished an utterance, for models that detect it (the
    utterance ends with the last committed segment); there is no silence-based endpointing.
  - `language`: the text's language once known (requested or detected).
- **`TranscriptionStream::finish(self) -> Result<Transcript, Self::Error>`:** decodes what is
  left and returns the whole transcript: the committed segments and the final form of the
  rest.
- **`Retranscribe<'a, T: Transcriber>`:** the stream of an offline model. It re-transcribes
  the audio after the last commit, with timestamps, once per `latency` of new audio (default
  1 s). A segment is committed when the next pass has the same trimmed text at the same
  position and it isn't that pass's last segment (LocalAgreement-2); committed audio is
  dropped, so passes cover the uncommitted tail only. A pass is clipped to its audio
  (segments starting at its end dropped, ends past it clamped): Whisper can time
  hallucinated text in the padding of a short window. Its errors are the model's (which
  must convert from `AudioError`), so an offline model's `Stream` can be
  `Retranscribe<'a, Self>`.

A fast preview with a best-quality final transcript (two passes) is app code: a stream for
the preview, then `Transcriber::transcribe` on the whole recording.

Not covered yet: loading a model by architecture behind one object-safe type.
