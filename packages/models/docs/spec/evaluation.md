# Evaluation

How `transcribe-eval` measures packages. Why it measures this way:
[MODELS-0001](../decisions/MODELS-0001-eval-method.md).

## Sets

Downloaded to `testdata/` (gitignored) on first use. Every set is sized so that one run,
including the openai-whisper reference on the CPU for the largest model, finishes within
10 minutes ([REC-0005](../../../../docs/decisions/REC-0005-test-budget.md)).

- **`librispeech-20`** (default): 20 utterances of LibriSpeech test-clean, drawn with
  `random.Random(0)` and sorted by id; 3.1 minutes of English read speech, 2–29 s each.
- **`librispeech-long`:** the first chapter of test-clean with at least 60 s of speech,
  joined in reading order with 0.3 s of silence between utterances
  (`testdata/librispeech-long.wav`, 62 s, 9 utterances; positions in
  `librispeech-long.json`). Three decoding windows, for long-form decoding.
- **`fleurs-de`, `fleurs-es`, `fleurs-fr`, `fleurs-ja`:** 10 utterances each of Google's FLEURS test split
  (read Wikipedia sentences, 5–25 s, CC-BY-4.0), drawn with `random.Random(0)` from the
  split's distinct files; references are the raw transcriptions. Only the drawn files are
  kept from the streamed archive (`testdata/fleurs/<config>/`). Run with `--language de`
  (etc.). Ten utterances are a smoke test of a language, not a measurement of it (#17).

## Runs

- **Packages** are decoded with the Python twin of the Rust decoder for their
  architecture (`whisper.Whisper`, `parakeet.Parakeet`, `nemotron.Nemotron`) on the
  package's Core ML models and
  compute units, after one warm-up. Whisper: without `--timestamps` in fixed 30 s windows,
  with it by long-form decoding; `--short-windows` adds a second run of each Whisper package
  with short encoder windows (only large-v3 and large-v3-turbo have them). Parakeet: always
  whole utterances (chunks above 30 s); `--timestamps` gives sentence segments. Nemotron
  and Parakeet realtime EOU: offline encoder windows, prompted with `--language` (`auto`:
  detected); with `--latency SECONDS`, streamed instead (`Nemotron.stream`, pushes of
  100 ms) with the attention context whose chunk is closest, the run named
  `<package> (stream <chunk> s)`. Cohere: chunks over 30 s, in `--language` (`auto`:
  English).
- **`--reference`** runs NVIDIA NeMo for Parakeet TDT and the cache-aware checkpoints
  (`nemo/<checkpoint>`: float32, CPU, `transcribe` with its default greedy decoding,
  sentence timestamps with `--timestamps`; the cache-aware ones offline with the package's
  offline attention context, or with `--latency` the stream's (offline with a stream's
  context is what the stream computes; `nemo/<checkpoint> (stream <chunk> s)`), prompted
  with the language, language tags and utterance ends dropped; NeMo doesn't restart after
  `<EOU>`, so Parakeet realtime EOU's text stops at its first one), transformers for Cohere
  (`transformers/<checkpoint>`: float32, CPU, greedy, its chunking, in a child process), and
  openai-whisper for Whisper checkpoints (from the manifest's `source`)
  in float32 and greedy:
  - without timestamps, `whisper.decode` in the same fixed 30 s windows;
  - with `--timestamps`, `whisper.transcribe` with temperature 0, no conditioning on
    previous text and the default no-speech skip; segments with empty text or zero
    duration are dropped, as in our decoder.
- `--language auto` lets the models detect the language; the default is `en`. Runs are
  scored in the set's language (English for LibriSpeech), whatever the models were asked
  for.

## Scores

- **Normalization:** openai-whisper's `EnglishTextNormalizer` for English (spelling,
  numbers, contractions), `BasicTextNormalizer` otherwise, on both reference and hypothesis.
- **WER:** substitutions, deletions and insertions per utterance from `jiwer`; corpus WER is
  total errors over total reference words. Japanese, Chinese and Korean are scored by
  characters (CER, spaces dropped), as their benchmarks are.
- **Differences:** `--baseline NAME` reports each run's corpus WER minus the baseline's,
  with a 95 % bootstrap interval (1,000 resamples of utterances with replacement, seed 0).
- **Timestamps:** with `--timestamps`, the segment count and the median distance from each
  segment boundary to the nearest baseline boundary on the same utterance.
- **Speed:** real-time factor (decoding time ÷ audio duration) and tokens per second, on
  the machine the run was made on.

## Reports

`testdata/eval/<set>[-timestamps]/<run>.json`: the summary (WER, counts, real-time factor,
tokens/s) and every utterance's reference, hypothesis, timings, errors and segments.
