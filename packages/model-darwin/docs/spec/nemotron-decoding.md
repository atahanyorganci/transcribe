# Nemotron decoding

How `transcribe_model_darwin::Nemotron` turns audio into a transcript, offline or streamed,
with the Core ML models of a [Nemotron package](../../../../docs/spec/nemotron-package.md)
(Nemotron 3.5 ASR, Parakeet realtime EOU). The Python decoder in
`transcribe_models.nemotron` (the rules in `transcribe_models.decode.nemotron`) implements
the same rules, and the Rust tests reproduce its transcripts and stream updates token for
token ([REC-0017](../../../../docs/decisions/REC-0017-coreml-only.md)): change both together.
The rules are NVIDIA NeMo's greedy RNN-T decoding (batch 1) with the package's attention
contexts ([REC-0019](../../../../docs/decisions/REC-0019-nemotron-offline.md),
[REC-0021](../../../../docs/decisions/REC-0021-cache-aware-streams.md)).

## Requests

- Audio must be at `config.sample_rate` (16 kHz). Less than one feature frame (160
  samples) gives an empty transcript.
- `language`, with a prompt (Nemotron): a key of `config.prompts` (a code of
  `config.languages`, or a locale such as `de-DE`); `None` uses the `auto` prompt, which
  lets the model detect the language. Without (Parakeet realtime EOU): a code of
  `config.languages` or one of its locales; `None` is the same.
- `Transcript::language` is the requested language's code (`de` for `de-DE`), else the
  detected one, else the model's only language.
- `Translate` is an error. `max_tokens_per_segment` doesn't apply.
- A stream's `latency` picks the right context of `config.streams` whose chunk ((right + 1)
  × 1,280 samples) is closest to it in whole samples (latency × 16,000, rounded), the
  smaller on ties; without one, `config.stream_default`.

## Windows

The encoder is cache-aware: its causal subsampling and convolutions and its attention
(`left` frames of context, chunks of C = right + 1 frames) give each frame a bounded left
context, which caches carry from one window to the next. So the audio is encoded in
windows, and their frames equal NeMo's encoding of the whole utterance with the same
attention context; there are no chunks to merge.

- The audio has `M = samples / 160` feature frames and `T = subsampled(M)` encoder frames,
  `subsampled` being three times `n / 2 + 1` (NeMo's encoded length).
- Windows are planned one at a time. A window of N frames covers `F = 8 N + 9` mel frames:
  - the first starts at mel frame −16 and has the first `8 N - 7` mel frames of the audio;
  - every later one starts at the 9 mel frames before its `8 N` new ones;
  - `lead` is the slice's mel frames before the audio (16 in the first window; 8 in the
    second of 1-frame windows), masked to zero: the causal padding.
- **Offline:** windows of `config.windows` with the offline chunk: the smallest size that
  holds the remaining frames, else the largest (packages of REC-0032 list one size, one
  chunk, so files are encoded as a stream with the offline context is). Each window's `mel_valid` is its mel frames
  before frame M (the virtual ones included), and it keeps `min(N, subsampled(mel_valid) -
  2)` encoder frames. The kept frames add up to T.
- **Streams:** windows of one chunk (N = C). While audio arrives, a window runs once the
  audio holds its slice's last sample (the last frame's STFT window), keeping all N frames;
  `finish` plans the rest as offline. A stream's frames are the offline frames with the
  stream's attention context.
- The front end's audio slice for a window starting at mel frame `a` starts at sample
  `160 a - 257` (one sample before the first frame's STFT window, for the pre-emphasis),
  zero outside the audio; `end` is the audio's length so far minus that start.
- The caches start at zero and pass from each window's outputs to the next window's inputs.
  `cached` is the encoder frames since the utterance started, at most `left`: 0 for the
  first window, which ignores the caches.

## Greedy decoding

From frame 0, blank label, zero LSTM state, over every kept encoder frame of every window
in order (the state carries across windows). The decoder gives the best token of the next
frames with the prediction network on the last emitted label: the
[native step](../../../../docs/spec/native-decoder.md) (version 3) runs `predict` after
each emitted token and `joint` on one frame at a time; a Core ML `decoder` call (version 2)
takes the next K = `config.decoder_frames` frames (zero rows past the window's kept
frames). Over the n frames looked at:

- if every one of the n available frames is blank, the frame advances by n;
- otherwise the frame advances to the first non-blank one, whose token is emitted at that
  frame; its label and the call's LSTM state become the next call's inputs;
- after `max_symbols` emissions at one frame, the frame advances by one.

This is NeMo's label looping (a blank advances one frame, a token keeps it): the
prediction network's output only changes at an emission, so frames between emissions are
scanned K per call instead of one.

**Utterance ends.** When `<EOU>` or `<EOB>` (`config.eou`, `config.eob`) is emitted at frame
t, the utterance restarts at the next chunk boundary `s = (t / C + 1) × C`: decoding stops
at frame s; the decoder restarts there (blank label, zero state), and so does the encoder
(the next window starts at frame s with `cached` = 0; an offline window that went past s
drops its frames from s on, and the next window encodes them again). The models are trained
on single utterances and emit nothing after one ends; NeMo's streaming resets them alike.
The rule depends on the tokens only, so offline decoding and streams give the same tokens.

## Language tags, text and segments

- **Tags:** tokens in `config.language_tags` are language tags; the model emits one after
  each sentence's terminal punctuation. The detected language is the most frequent tag's
  (the first on ties). Tags are dropped before text and segments.
- **Text:** SentencePiece decoding, as Parakeet's. Utterance ends are not text.
- **Token times:** start = frame × 80 ms, end = start + 80 ms (NeMo's RNN-T timestamps; no
  punctuation refinement).
- **Segments:** a segment ends at an utterance end, and at a token whose text ends with `.`,
  `!` or `?` and that ends a word (the next token starts one or is an utterance end, or
  there is none), and at the last token, as Parakeet's
  ([parakeet-decoding.md](parakeet-decoding.md#text-and-segments)). It is timed by its text
  tokens. Offline with timestamps, one segment each; without, one segment from 0 to the end
  of the audio.

## Streams

After each push, the stream encodes and decodes the windows whose audio arrived, and splits
the tokens after the last committed segment (tags aside) with the segment rules, for audio
that goes on: a sentence end is decided once the next token arrives.

- `committed`: the decided segments; `end_of_utterance` if one ended at `<EOU>`.
- `tentative`: the remaining tokens split as if the audio had ended.
- `language`: as `Transcript::language`, from the tags so far.
- `finish` encodes the rest, commits everything, and returns the committed segments.

Audio before the next window's slice is dropped. Tokens are never revised, so committed and
tentative segments only grow; text lags the audio by the chunk plus the next window's
right half of the STFT (16 ms) and the compute.

## Statistics

`Nemotron::stats()` (after a transcription or a finished stream): windows, front-end time,
encoder time, decoding time, decoder calls (the native step's `joint` calls, one per frame
looked at; Core ML calls of K frames) and the time inside them (with the native step's
`predict`), tokens (language tags and utterance ends included).

## Known differences from NeMo

- The encoder computes in float16 on the Neural Engine with compressed weights and the
  decoder step in int8 (version 3), so tokens are not NeMo's float32 tokens one for one;
  punctuation differs most.
  WER against NeMo float32 (offline, same lookahead, Apple M4; version 2 packages with a
  float16 Core ML decoder): LibriSpeech-20 2.20 % against 2.00 %; FLEURS de / fr / es / ja
  (CER) 12.32 / 15.87 / 8.20 / 11.91 % against 10.90 / 14.68 / 8.20 / 10.39 %; the 62 s clip
  2.11 % against 2.11 %. Version 3 (int8 decoder step) against version 2 on the same day:
  LibriSpeech-20 2.20 / 2.00 %, FLEURS de 12.32 / 12.32 %, fr 15.48 / 15.48 %, es 8.59 /
  9.38 %, ja (CER) 10.82 / 10.61 %; Parakeet realtime EOU LibriSpeech-20 2.00 / 2.00 %.
  Streams:
  [REC-0021](../../../../docs/decisions/REC-0021-cache-aware-streams.md#evidence).
- NeMo starts the segment after a tag with the tag (`<en-US> Stuff it …`); here tags are
  dropped.
- NeMo's offline transcription doesn't restart after an utterance end, so Parakeet realtime
  EOU stops transcribing at its first `<EOU>`; NeMo's streaming restarts at the next chunk
  but also drops its feature buffer, which the restart here keeps (the 9 mel frames before
  the window).
