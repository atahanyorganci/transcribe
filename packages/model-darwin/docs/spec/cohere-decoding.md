# Cohere Transcribe decoding

How `transcribe_model_darwin::Cohere` turns audio into a transcript with the Core ML models
of a [Cohere package](../../../../docs/spec/cohere-package.md). The Python decoder in
`transcribe_models.cohere` (the rules in `transcribe_models.decode.cohere`) implements the
same rules, and the Rust tests reproduce its transcripts token for token
([REC-0017](../../../../docs/decisions/REC-0017-coreml-only.md)): change both together. The
rules are transformers' `CohereAsrForConditionalGeneration.generate` (greedy) with the
processor's chunking ([REC-0020](../../../../docs/decisions/REC-0020-cohere-transcribe.md)).

## Requests

- Audio must be at `config.sample_rate` (16 kHz).
- `language`: a key of `config.prompts` (one of the 14 languages); `None` uses
  `config.default_language` (English): the model can't detect the language.
  `Transcript::language` is the language used.
- `Translate` is an error. `timestamps` changes nothing (the model has none);
  `max_tokens_per_segment` doesn't apply.

## Chunks

As the reference's feature extractor (`CohereAsrFeatureExtractor`):

- Audio of at most `max_clip − search` samples (30 s) is one chunk.
- Longer audio is cut from the start: a chunk that would reach the end of the audio is the
  last; otherwise it ends at the start of the quietest `energy_window`-sample window (1,600,
  non-overlapping, starting at `lo`, `lo + 1,600`, … below `hi − 1,600`, the first on ties)
  of `[lo, hi)` = its last `search` samples (`[start + max_clip − search, start +
  max_clip)`), or at the middle of that range if it holds at most one window. The next chunk
  starts there; chunks don't overlap.
- Energies are differences of sequential `f64` prefix sums of squares, so the Rust and
  Python decoders pick the same window (the reference computes them in float32 and could
  break a near-tie differently).

## One chunk

1. **Encode.** The chunk is zero-padded to the shortest of `config.audio_buckets` that holds
   it; the front end and the four encoder segments of that bucket run in order, and the
   last one's cross-attention keys and values are copied into the leading frames of the
   decoder's `cross_k` / `cross_v` states. `cross_mask` is 0 for the chunk's valid encoder
   frames (`ceil(samples / 160 / 8)`) and −10000 for the rest; stale frames past them are
   masked. The decoder state lives as long as the model: every self-attention slot a chunk
   attends to is written in that chunk first.
2. **Prompt.** The language's 10-token prompt from offset 0: in one `prompt` call over the
   chunk's `encoder_3` outputs (version 2 packages), whose keys and values are written into
   the decoder's caches at offsets 0–9; token by token through the decoder otherwise.
3. **Greedy.** The best token of the last logits (float16 from the decoder; the first on
   ties) until `eos`, or until the last decoder position (`dec_positions`) is written. The
   chunk's tokens exclude the prompt and `eos`.

## Text and segments

- **Text:** SentencePiece decoding with byte fallback (runs of `<0xXX>` pieces as UTF-8,
  invalid bytes replaced) and special tokens skipped, trimmed.
- **Segments:** one per chunk with text, from its first to its last sample.
- **Transcript text:** the segments' texts joined with a space, or with nothing for
  `config.no_space_languages` (Japanese, Chinese), as the reference reassembles chunks.

## Statistics

`Cohere::stats()`: chunks (`windows`), front-end time, encoder time (with the hand-over of
the cross-attention keys and values to the decoder's state), decoding time (prompt and
greedy steps), decoder calls and the time inside them, tokens.

## Known differences from transformers

- The encoder and decoder compute in float16 on the Neural Engine with 6-bit weights.
  WER against transformers in float32 (Apple M4): LibriSpeech-20 0.80 % against 0.80 %; the
  62 s clip 0.70 % against 0.70 %; FLEURS de / fr / es / ja (CER) 3.79 / 9.52 / 2.73 / 2.60 %
  against 3.79 / 10.71 / 2.34 / 3.25 %.
- The reference adds deterministic dither (1e-5) to the features; it is off here (and in
  the reference runs the exports are checked against).
