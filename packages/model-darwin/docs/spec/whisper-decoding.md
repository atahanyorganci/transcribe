# Whisper decoding

How `transcribe_model_darwin::Whisper` turns audio into a transcript with the Core ML
models of a [Whisper package](../../../../docs/spec/whisper-package.md). The Python decoder
in `transcribe_models.whisper` (rules in `transcribe_models.decode.whisper`) implements the
same rules step for step, and the Rust tests reproduce its transcripts token for token
([REC-0017](../../../../docs/decisions/REC-0017-coreml-only.md)): change both together.

## Requests

- Audio must be at `config.sample_rate` (16 kHz).
- `language`: must be one of `config.languages` (`en` only for English-only checkpoints).
  `None` on a multilingual model detects the language on the first window and keeps it for
  the rest of the audio.
- `Translate` on an English-only checkpoint is an error.
- `max_tokens_per_segment` defaults to `config.max_tokens` (`n_text_ctx / 2`) and is further
  limited to the decoder positions left after the prompt (`config.decoder_positions`, or
  `n_text_ctx` in version 1 packages).

## One window

1. **Encode.** The window is zero-padded to an encoder length, and the `frontend` and
   `encoder` functions of that length run.
   - With `short_windows` (default): the shortest of `config.audio_buckets` that holds the
     window (10, 20 or 30 s; packages have the short lengths only for large-v3 and
     large-v3-turbo, [REC-0016](../../../../docs/decisions/REC-0016-short-window-models.md)).
     Otherwise 30 s.
   - The cross-attention keys and values are copied into the leading frames of the
     decoder's `cross_k`/`cross_v` states; `cross_mask` is 0 for those frames and −10000
     for the rest. One decoder state lives as long as the model: every self-attention slot
     a window attends to is written in that window first, and stale cross frames are
     masked.
2. **Prompt.** `<|startoftranscript|>`, then on multilingual models the language and the
   task token, then `<|notimestamps|>` unless timestamps are on, from offset 0. With a
   `prompt` model (version 3, multilingual) and a window encoded at `prompt_samples`, its
   first `prompt_tokens` tokens (start of transcript, language, task) are decoded in one
   call, the rest token by token; otherwise every token is a decoder step.
   - Without a language, the most likely language token among `config.languages` in the
     `<|startoftranscript|>` logits is chosen (ties go to the last code in sorted order),
     then the rest of the prompt follows. With a `prompt` model, the block first assumes
     English: its first position doesn't see the later tokens, so its logits are the
     `<|startoftranscript|>` logits; if they pick another language, the block runs again
     with it (only its last position's logits replace the first call's)
     ([REC-0031](../../../../docs/decisions/REC-0031-whisper-prompt.md)).
   - The `<|startoftranscript|>` logits also give the no-speech probability: softmax at
     `tokens.no_speech`, in float64.
3. **Sample.** On the host, in float64: the last logits (float16 from the decoder) plus the
   suppression bias (`suppress_tokens`, plus `suppress_blank` at the first sampled token)
   and, when timestamps are on, Whisper's timestamp rules (`ApplyTimestampRules`); the
   first highest score wins ties. Log-probabilities are float64 and summed in float64.
   Timestamps are forced when the log-sum-exp of the timestamp scores exceeds the best
   text score (the softmax normalizer cancels from both sides of `ApplyTimestampRules`'
   comparison). The sum of log-probabilities only decides silence (below), so it is
   computed only when the no-speech probability is above 0.6; otherwise it is NaN.
4. **Step.** The decoder runs on the sampled token at the next offset. Steps run one after
   another; a step after the last allowed token is not run.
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

## Statistics

`Whisper::stats()` describes the last call: windows, front-end time, encoder time (with the
hand-over of the cross-attention keys and values to the decoder's state), decoding time
(language detection, prompt and sampling), decoder calls and the time inside them, and
generated tokens.

## Known differences from openai-whisper

- The log-mel spectrogram is normalized per encoder window (its maximum − 8 dB clamp);
  `whisper.transcribe` normalizes over the whole file. The last window is padded with
  silent audio, where OpenAI pads the spectrogram.
- Short windows are encoded at 10 or 20 s; OpenAI always uses 30 s.
- The encoder and decoder compute in float16 with compressed weights (6-bit palettes by
  default), so transcripts are close to OpenAI's float32 ones but not equal.
- Greedy decoding only: no temperature fallback ([#9](https://github.com/atahanyorganci/transcribe/issues/9)), no beam search, no
  conditioning on the previous window's text ([#10](https://github.com/atahanyorganci/transcribe/issues/10)), no word timestamps
  ([#11](https://github.com/atahanyorganci/transcribe/issues/11)).

Measured effect (LibriSpeech-20 with timestamps, WER of the 6-bit packages in 30 s windows
against openai-whisper's float32 `transcribe` with the same options, Apple M4): tiny.en
3.00 % against 3.40 %, small 2.20 % against 2.20 %, large-v3 1.40 % against 1.80 %,
large-v3-turbo 1.20 % against 0.80 %.
