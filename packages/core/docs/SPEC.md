# `transcribe-core` - Platform-independent speech-to-text contract

The types and the trait an application programs against, independent of the model, the
runtime and the platform. Applications depend on `transcribe-core` for the API and pick an
implementation (such as `transcribe-model-darwin` on Apple silicon) at build time. The crate
has no dependencies besides `thiserror`.

## Services

### `Transcriber`

Offline speech-to-text over a whole buffer of audio. It abstracts over the model family
(Whisper, the Parakeet transducers), the runtime (Core ML on Apple silicon) and the device.

- **`info() -> &ModelInfo`:** what the loaded model accepts:
  - `name`, e.g. `whisper-large-v3-turbo-coreml`;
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

Not covered yet: streaming input (audio in chunks, partial results, end of utterance) —
[REC-0012](../../../docs/decisions/REC-0012-streaming-api.md); and loading a model by
architecture behind one object-safe type.
