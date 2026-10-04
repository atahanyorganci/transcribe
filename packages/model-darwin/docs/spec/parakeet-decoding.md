# Parakeet decoding

How `transcribe_model_darwin::Parakeet` turns audio into a transcript with the Core ML
models of a [Parakeet TDT package](../../../../docs/spec/parakeet-package.md). The Python
decoder in `transcribe_models.parakeet` (the loop in `transcribe_models.decode.parakeet`)
implements the same rules, and the Rust tests reproduce its transcripts token for token
([REC-0017](../../../../docs/decisions/REC-0017-coreml-only.md)): change both together.
The rules are NVIDIA NeMo's greedy TDT decoding (`transcribe`, batch 1).

## Requests

- Audio must be at `config.sample_rate` (16 kHz). Fewer than two feature frames (320
  samples) give an empty transcript: NeMo can't normalize one frame.
- `language`: must be one of `config.languages`. The model detects the language itself;
  the code only sets `Transcript::language`. Without one, a single-language model (v2)
  reports it (`en`), and a multilingual one (v3) reports none.
- `Translate` is an error. `max_tokens_per_segment` doesn't apply.

## Chunks

Audio longer than the chunk length (the largest bucket, 30 s; or
`ParakeetOptions::chunk_samples`, at most that) is cut into overlapping chunks. Cuts fall at
quiet points, because Parakeet transcribes a window that starts or ends inside a word badly
([DARWIN-L-0002](../lessons/DARWIN-L-0002-parakeet-window-edges.md)):

- **Quiet point** of a range: the center of the 400-sample window with the least energy
  (sum of squares) among windows starting every 160 samples in the range; the first on
  ties. Energies are differences of float64 prefix sums, so the Rust and Python decoders
  pick the same point.
- With `size` the chunk length and `overlap` = `config.chunk_overlap`, at most a quarter of
  `size`: the first chunk starts at 0. A chunk that would not reach the end of the audio
  ends at the quiet point of its last `overlap / 2` samples (window centers in
  `[start + size − overlap / 2, start + size]`). The next chunk is planned to start at
  `start + size − overlap` and starts at the quiet point of the half-overlap before that
  (windows starting in `[planned − overlap / 2, planned)`), before the previous end. The
  last chunk ends at the end of the audio.
- Each chunk keeps the samples from the middle of its overlap with the previous chunk to the
  middle of its overlap with the next one.

## One chunk

1. **Encode.** The chunk is zero-padded to the shortest bucket that holds it (5, 10, 15 or
   30 s),
   and the `frontend` and `encoder` functions of that bucket run with the chunk's length.
2. **Decode.** From frame 0, blank label, zero LSTM state, one decoder step per greedy
   step until the frame reaches the chunk's encoder length: the
   [native step](../../../../docs/spec/native-decoder.md) (version 3: `predict` after each
   emitted token, `joint` on every step's frame) or one Core ML `decoder` call (versions 1
   and 2, the current frame's encoder row, the last emitted label and the LSTM state in, the
   logits and the new state out):
   - the prediction network runs on the last emitted label and state, and the joint on
     the current frame; the host chooses the best token (blank included; the first of
     equal float16 logits) and the best duration (of `durations`) independently;
   - a blank with duration 0 advances one frame;
   - a non-blank token is emitted at the current frame with its duration, and its label
     and the call's LSTM state become the next call's inputs;
   - the frame advances by the duration;
   - after `max_symbols` emissions in a row at one frame without advancing, the frame
     advances by one.
3. Tokens keep their chunk-relative frame and duration.

## Merging chunks

Tokens are grouped into words: a word starts at a piece beginning with `▁` (or at a chunk's
first token) and includes the pieces that follow, punctuation included. A chunk keeps the
words whose first token starts inside its keep range (`chunk start + frame × 1,280` samples);
the kept words of all chunks, in order, are the transcript's tokens. Words are never split
between chunks.

## Text and segments

- **Text:** SentencePiece decoding: pieces joined, `▁` as a space, the leading space of a
  first normal piece removed, `<unk>` as ` ⁇ ` (equal to `decode_ids`).
- **Token times:** start = chunk start + frame × 80 ms, end = start + duration × 80 ms. A
  token whose own text is a punctuation character of `config.punctuation` starts and ends
  where the previous token ends (NeMo `_refine_timestamps_tdt`).
- **With timestamps (default):** a segment ends at a token whose text ends with `.`, `!` or
  `?` and that ends a word (the next token starts one, or there is none), and at the last
  token. Its start is its first token's start, its end its last token's end; text is the
  segment's tokens decoded and trimmed. Segments with empty text are dropped. On audio of
  one chunk, segments equal NeMo's sentence timestamps.
- **Without timestamps:** one segment per chunk, from its keep range's start to its end (the
  audio's end at most), with the chunk's kept tokens.

## Statistics

`Parakeet::stats()`: chunks (`windows`), front-end time, encoder time, decoding time,
decoder calls (greedy steps; the native step's `joint` calls) and the time inside them (with
the native step's `predict`), and tokens.

## Known differences from NeMo

- Audio longer than one chunk (30 s): NeMo attends over the whole recording (memory grows
  with its square); here chunks are decoded independently and merged by words, which can
  change punctuation or capitalization next to the cuts.
- The encoder computes in float16 on the Neural Engine with 6-bit weights and the decoder
  step in int8 (version 3), so tokens are not NeMo's float32 tokens one for one.
  LibriSpeech-20 WER on an Apple M4: v2 1.60 % (NeMo 1.40 %), v3 1.40 % (NeMo 1.80 %); FLEURS
  de / fr / es (v3): 5.69 / 9.13 / 5.08 %.
