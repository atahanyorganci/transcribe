# Nemotron decoding

How `transcribe_model_darwin::Nemotron` turns audio into a transcript with the Core ML
models of a [Nemotron package](../../../../docs/spec/nemotron-package.md). The Python
decoder in `transcribe_models.nemotron` (the rules in `transcribe_models.decode.nemotron`)
implements the same rules, and the Rust tests reproduce its transcripts token for token
([REC-0017](../../../../docs/decisions/REC-0017-coreml-only.md)): change both together. The
rules are NVIDIA NeMo's offline greedy RNN-T decoding (`transcribe`, batch 1) with the
1.12 s lookahead ([REC-0019](../../../../docs/decisions/REC-0019-nemotron-offline.md)).

## Requests

- Audio must be at `config.sample_rate` (16 kHz). Less than one feature frame (160
  samples) gives an empty transcript.
- `language`: a key of `config.prompts` (a code of `config.languages`, or a locale such as
  `de-DE`); `None` uses the `auto` prompt, which lets the model detect the language.
  `Transcript::language` is the requested language's code (`de` for `de-DE`), else the
  detected one.
- `Translate` is an error. `max_tokens_per_segment` doesn't apply.

## Windows

The encoder is cache-aware: its causal subsampling and convolutions and its attention
(56 frames of left context, chunks of 14 frames) give each frame a bounded left context,
which caches carry from one window to the next. So the audio is encoded in windows, and
their frames equal NeMo's encoding of the whole utterance; there are no chunks to merge.

- The audio has `M = samples / 160` feature frames and `T = subsampled(M)` encoder frames,
  `subsampled` being three times `n / 2 + 1` (NeMo's encoded length).
- Windows are planned in order: the smallest of `config.windows` that holds the remaining
  frames, else the largest. A window of N frames covers `F = 8 N + 9` mel frames:
  - the first starts at mel frame −16 (`lead` = 16 virtual frames, masked to zero, which
    stand for the causal padding) and has the first `8 N - 7` mel frames of the audio;
  - every later one starts at the 9 mel frames before its `8 N` new ones (`lead` = 0).
- Each window's `mel_valid` is its mel frames before frame M (the virtual ones included),
  and it keeps `min(N, subsampled(mel_valid) - 2)` encoder frames. The kept frames add up
  to T.
- The front end's audio slice for a window starting at mel frame `a` starts at sample
  `160 a - 257` (one sample before the first frame's STFT window, for the pre-emphasis),
  zero outside the audio; `end` is the audio's length minus that start.
- The caches start at zero and pass from each window's outputs to the next window's inputs.

## Greedy decoding

From frame 0, blank label, zero LSTM state, over every kept encoder frame of every window
in order (the state carries across windows). One decoder call takes the next K =
`config.decoder_frames` frames (zero rows past the frames encoded so far) and returns the
best token of each, with the prediction network on the last emitted label:

- if every one of the n available frames is blank, the frame advances by n;
- otherwise the frame advances to the first non-blank one, whose token is emitted at that
  frame; its label and the call's LSTM state become the next call's inputs;
- after `max_symbols` emissions at one frame, the frame advances by one.

This is NeMo's label looping (a blank advances one frame, a token keeps it): the
prediction network's output only changes at an emission, so frames between emissions are
scanned K per call instead of one.

## Language tags, text and segments

- **Tags:** tokens in `config.language_tags` are language tags; the model emits one after
  each sentence's terminal punctuation. The detected language is the most frequent tag's
  (the first on ties). Tags are dropped before text and segments.
- **Text:** SentencePiece decoding, as Parakeet's.
- **Token times:** start = frame × 80 ms, end = start + 80 ms (NeMo's RNN-T timestamps; no
  punctuation refinement).
- **With timestamps (default):** a segment ends at a token whose text ends with `.`, `!` or
  `?` and that ends a word, and at the last token, as Parakeet's
  ([parakeet-decoding.md](parakeet-decoding.md#text-and-segments)).
- **Without timestamps:** one segment from 0 to the end of the audio.

## Statistics

`Nemotron::stats()`: windows, encoder time (front end included), decoding time, tokens
(language tags included).

## Known differences from NeMo

- The encoder and decoder compute in float16 on the Neural Engine with 6-bit encoder
  weights, so tokens are not NeMo's float32 tokens one for one; punctuation differs most.
  WER against NeMo float32 (offline, same lookahead, Apple M4): LibriSpeech-20 2.20 % against
  2.00 %; FLEURS de / fr / es / ja (CER) 12.32 / 15.87 / 8.20 / 11.91 % against 10.90 / 14.68
  / 8.20 / 10.39 %; the 62 s clip 2.11 % against 2.11 %.
- NeMo starts the segment after a tag with the tag (`<en-US> Stuff it …`); here tags are
  dropped.
