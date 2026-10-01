# Parakeet decoding

How `transcribe_model_darwin::Parakeet` turns audio into a transcript with the graphs of a
[Parakeet TDT package](../../../../docs/spec/parakeet-package.md). The Python decoder in
`transcribe_model_mlx.decode.parakeet` implements the same rules, and the Rust tests
reproduce its transcripts token for token
([REC-0004](../../../../docs/decisions/REC-0004-reference-chain.md)): change both together.
Audio of at most one chunk decodes exactly like NVIDIA NeMo's `transcribe` (greedy, batch 1)
([REC-0013](../../../../docs/decisions/REC-0013-parakeet-graphs.md)).

## Requests

- Audio must be at `config.sample_rate` (16 kHz). Fewer than two feature frames (320
  samples) give an empty transcript: NeMo can't normalize one frame.
- `language`: must be one of `config.languages`. The model detects the language itself;
  the code only sets `Transcript::language`. Without one, a single-language model (v2)
  reports it (`en`), and a multilingual one (v3) reports none.
- `Translate` is an error. `max_tokens_per_segment` doesn't apply.

## Chunks

Audio longer than the chunk length (the largest bucket: 120 s on MLX, 30 s on Core ML; or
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

1. **Encode.** The chunk is zero-padded to the shortest bucket that holds it and encoded
   with its length; the output is evaluated before decoding.
2. **Decode.** From frame 0, blank label, zero LSTM state: calls of the `decoder` graph,
   each `decode_steps` greedy steps, until the returned frame reaches the chunk's encoder
   length. Each call is scheduled (`async_eval`) before the previous call's tokens are
   read, so the host and the device work at the same time. One step:
   - the prediction network runs on the last emitted label and state, and the joint on
     the current frame; the best token (blank included) and the best duration are chosen
     independently;
   - a blank with duration 0 advances one frame;
   - a non-blank token is emitted at the current frame with its duration, and becomes the
     prediction network's input and state;
   - the frame advances by the duration;
   - after `max_symbols` emissions in a row at one frame without advancing, the frame
     advances by one.
3. Tokens keep their chunk-relative frame and duration.

## Core ML packages

Encoding runs the `frontend` and `encoder` functions of the shortest bucket (15 or 30 s)
that holds the chunk. Decoding applies the same rules, one `decoder` call per step: the call
returns the step's token and duration for the current frame (the host passes that frame's
encoder row, the last emitted label and the LSTM state); a blank with duration 0 advances
one frame; an emission takes the call's new LSTM state and label; `max_symbols` forces the
frame forward as above. `transcribe_model_mlx.coreml.parakeet.Parakeet` (Python) is the twin;
the Rust tests reproduce its transcripts token for token. The Neural Engine computes in
float16, so transcripts are not NeMo's token for token (LibriSpeech-20: 1.80 % WER, NeMo's
float32 1.80 %).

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

## Statistics and memory

`Parakeet::stats()`: chunks (`windows`), encoder time, decoding time, tokens, and with
`track_memory` the peak MLX memory while encoding and while decoding.

## Known differences from NeMo

- Audio longer than one chunk (120 s on MLX, 30 s on Core ML): NeMo attends over the whole
  recording (memory grows with its square); here chunks are decoded independently and
  merged by words, which can change punctuation or capitalization next to the cuts.
- Nothing else measured: on LibriSpeech-20 and the 62 s clip, float32 packages give NeMo's
  tokens, frames, durations, text and segment times.
