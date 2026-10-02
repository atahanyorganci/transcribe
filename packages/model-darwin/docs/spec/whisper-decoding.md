# Whisper decoding

How `transcribe_model_darwin::Whisper` turns audio into a transcript with the graphs of a
[Whisper package](../../../../docs/spec/whisper-package.md). The Python decoder in
`transcribe_model_mlx.decode.whisper` implements the same rules step for step, and the Rust
tests reproduce its transcripts token for token
([REC-0004](../../../../docs/decisions/REC-0004-reference-chain.md)): change both together.

## Requests

- Audio must be at `config.sample_rate` (16 kHz).
- `language`: must be one of `config.languages` (`en` only for English-only checkpoints).
  `None` on a multilingual model detects the language on the first window and keeps it for
  the rest of the audio.
- `Translate` on an English-only checkpoint is an error.
- `max_tokens_per_segment` defaults to `config.max_tokens` (`n_text_ctx / 2`) and is further
  limited to the decoder context left after the prompt.

## One window

1. **Encode.** The window is zero-padded to an encoder length and encoded; the encoder
   output is evaluated before decoding starts, so its time is measured on its own.
   - With `short_windows` (default): the shortest of `config.audio_buckets` that holds the
     window (10, 20 or 30 s; Core ML packages have the short lengths only for large-v3 and
     large-v3-turbo, [REC-0016](../../../../docs/decisions/REC-0016-short-window-models.md)).
     Otherwise 30 s.
2. **Prompt.** `<|startoftranscript|>`, then on multilingual models the language and the
   task token, then `<|notimestamps|>` unless timestamps are on.
   - With a known language, the whole prompt is one decoder call (padded to
     `config.prompt_tokens`).
   - Without one, the first call decodes `<|startoftranscript|>` alone; the most likely
     language token among `config.languages` is chosen (ties go to the last code in sorted
     order), and a second call decodes the rest of the prompt.
   - The `<|startoftranscript|>` logits also give the no-speech probability: softmax at
     `tokens.no_speech`.
3. **Sample.** Each step runs the `sampler` graph on the last logits with the suppression
   bias (`suppress_tokens`, plus `suppress_blank` at the first sampled token) and, when
   timestamps are on, Whisper's timestamp rules. The sampler returns the token, its
   log-probability and the rules' next state; all of it stays on the device.
4. **Overlap.** The decoder step for the sampled token is scheduled (`async_eval`) before the
   token is read back, so the host and the device work at the same time. The self-attention
   caches are handed to the decoder (not kept), so MLX updates them in place.
5. **Stop** at end-of-text or after `max_tokens` tokens. The window's result is its sampled
   tokens (without the prompt and end-of-text), the sum of their log-probabilities
   (end-of-text included) and the no-speech probability.

## Without timestamps (`timestamps: false`)

The audio is cut into consecutive 30 s windows (the last one shorter). Each window is
decoded as above and becomes one segment spanning the window, with the decoded text
trimmed.

## With timestamps (default)

As `whisper.transcribe` with temperature 0 and without conditioning on previous text:

- **Seek loop.** Positions are in mel frames (100 per second). Each window starts at `seek`
  and spans at most 30 s of the remaining audio.
- **Silence.** A window whose no-speech probability is above 0.6 and whose average
  log-probability (sum over tokens + 1) is at most −1.0 produces nothing; `seek` advances by
  the whole window.
- **Segments.** The sampled tokens split where two timestamp tokens follow each other
  (`segments::split_window`). A segment starts and ends at its first and last timestamp:
  `window start + (token − timestamp_begin) × 0.02 s`.
- **Advancing.**
  - If the window ends with a single timestamp, every segment is complete and `seek`
    advances by the whole window.
  - Otherwise the last segment was cut off: `seek` advances to the end of the last complete
    segment (`(timestamp − timestamp_begin) × 2` frames), so the cut-off speech is decoded
    again in the next window.
  - A window without timestamp pairs is one segment, ending at its last timestamp if it has
    one other than `<|0.00|>`, else at the window's end; `seek` advances by the whole
    window.
  - If that would not move `seek` (a last timestamp of `<|0.00|>`), it advances by the
    whole window instead.
- **Kept segments.** Segments with zero duration or empty text are dropped, as
  `whisper.transcribe` does.

## Statistics and memory

`Whisper::stats()` describes the last call: windows, encoder time, decoder time (language
detection, prompt and sampling), generated tokens, and with `track_memory` the peak MLX
memory while encoding and while decoding (the stream is synchronized before each window, so
the previous window's speculative step isn't counted).

## Known differences from openai-whisper

- The log-mel spectrogram is normalized per encoder window (its maximum − 8 dB clamp);
  `whisper.transcribe` normalizes over the whole file. The last window is padded with
  silent audio, where OpenAI pads the spectrogram.
- Short windows are encoded at 10 or 20 s; OpenAI always uses 30 s.
- Greedy decoding only: no temperature fallback ([#9](https://github.com/atahanyorganci/transcribe/issues/9)), no beam search, no
  conditioning on the previous window's text ([#10](https://github.com/atahanyorganci/transcribe/issues/10)), no word timestamps
  ([#11](https://github.com/atahanyorganci/transcribe/issues/11)).

Measured effect on long-form transcription (4-minute LibriSpeech clip): tiny.en matches
OpenAI's WER and segments exactly; tiny is +0.16 pp with the same 54 segments
([REC-0007](../../../../docs/decisions/REC-0007-timestamp-sampler.md)).

## Core ML packages

The same requests, windows, seek loop, segments and silence rule, with these differences
(`transcribe_model_mlx.coreml.whisper.Whisper` is the Python twin; the Rust tests reproduce
its transcripts token for token):

- **Encode.** The `frontend` and `encoder` functions of the window's length run, and the
  cross-attention keys and values are copied into the leading frames of the decoder's
  `cross_k`/`cross_v` states; `cross_mask` is 0 for those frames and −10000 for the rest.
  One decoder state lives as long as the model: every self-attention slot a window attends
  to is written in that window first, and stale cross frames are masked.
- **Prompt.** Token by token from offset 0. `<|startoftranscript|>` comes first; on a
  multilingual model without a language its logits pick the language (the same rule), then
  the rest of the prompt follows. The no-speech probability is the softmax of those logits
  at `tokens.no_speech`, in float64.
- **Sample.** On the host: the logits (float16 from the decoder) plus the suppression bias,
  and with timestamps the rules of the MLX `sampler` graph, computed in float64; the first
  highest score wins ties. The log-probabilities are float64 and summed in float64.
- **Steps** run one after another (no overlap); a step after the last allowed token is not
  run.
