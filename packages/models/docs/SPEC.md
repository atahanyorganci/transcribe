# `transcribe-models` - Speech models for transcribe: ports, export and evaluation

The Python side of the repository: PyTorch ports of the speech models, converted with
coremltools and written as [model packages](../../../docs/spec/model-package.md) that
`transcribe-model-darwin` runs from Rust on Core ML; their verification against the
reference implementations (openai-whisper, NVIDIA NeMo); the Python twins of the Rust
decoders; and evaluation by word error rate and energy. It is a member of the repository's
uv workspace.

## API

- **`transcribe_models.manifest`:** `read(dir)`, a package's manifest; formats other than
  `FORMAT` (3) raise `ValueError` ([model-package.md](../../../docs/spec/model-package.md)).
  Imports no coremltools.
- **`transcribe_models.package`:** writing and running packages.
  - `write(out, name=, architecture=, license=, source=, config=, vocabulary=, models=)`:
    compiles each `Model(name, package, compute_units, functions, compression)`
    (`.mlpackage`) into a format 3 package and returns its manifest.
  - `save_multifunction(packages, out)`: one multifunction model from single-function
    ones, shared weights stored once.
  - `compress(package, out, compression, palettes)` with `COMPRESSION` (`pal6`, `int8`,
    `fp16`) and `KMeansPalettes` (k-means cached across the functions of a model).
  - `load(dir, name, function, compute_units)`: a `Runner` whose `predict` keeps every
    input alive and copies the outputs ([MODELS-L-0002](lessons/MODELS-L-0002-coremltools-inputs.md));
    `size(manifest)`, the bytes of a package's models.
- **`transcribe_models.whisper`, `transcribe_models.parakeet`:** per architecture, the
  PyTorch modules converted, `export(name, root, compression)`, `write_references(out)`,
  and `Whisper(dir, short_windows=True)` / `Parakeet(dir)`: the Python twins of the Rust
  decoders on the package's Core ML models ([export.md](spec/export.md)).
- **`transcribe_models.decode.whisper`, `transcribe_models.decode.parakeet`:** decoding on
  the host, shared by the twins and specified by
  [whisper-decoding.md](../../model-darwin/docs/spec/whisper-decoding.md) and
  [parakeet-decoding.md](../../model-darwin/docs/spec/parakeet-decoding.md): windows,
  prompts, the sampler (`sample`, `SamplerState`) and segments; chunks at quiet points
  (`chunks`, `quietest`), the greedy TDT loop, words and token times. A subclass supplies
  `encode` and `step`.
- **`transcribe_models.reference`:** the test audio (`reference_audio`, `read_wav`,
  `REFERENCE_AUDIO`, `LONG_AUDIO`), the export gate (`SANITY_WER`), and per architecture
  the reference implementation and checkpoint: `reference.whisper` (`load`,
  `decoding_config`), `reference.parakeet` (`load`, `CHECKPOINTS`, `LANGUAGES`, `Dims`,
  `dims_of`, `vocabulary_file`, `punctuation`, `nemo_hypothesis`).
- **`transcribe_models.eval`:** datasets, WER and runners
  ([evaluation.md](spec/evaluation.md)).
- **`transcribe_models.paths`:** `repo_root()` (the directory whose `pyproject.toml`
  declares the uv workspace), `models_dir()`.

Exported packages go to `<repo>/models/` and test audio to `<repo>/testdata/`, both
gitignored and shared with the Rust tests ([REC-0003](../../../docs/decisions/REC-0003-repo-layout.md)).

## Application

All three are console scripts installed by `uv sync` and run from anywhere in the
repository. Every run is sized to finish within 10 minutes on the development machine
([REC-0005](../../../docs/decisions/REC-0005-test-budget.md)).

### `transcribe-export`

- `transcribe-export whisper <checkpoint>... [--compression pal6|int8|fp16] [--out DIR]`:
  OpenAI checkpoints (`tiny.en`, `base`, `base.en`, `small`, `small.en`, `medium`,
  `medium.en`, `large-v3-turbo`, `large-v3`) → `models/whisper-<checkpoint><suffix>`.
- `transcribe-export parakeet <checkpoint>... [--compression …] [--out DIR]`: NVIDIA
  Parakeet TDT (`tdt-0.6b-v2`, `tdt-0.6b-v3`) → `models/parakeet-<checkpoint><suffix>`.
- Each export converts the checkpoint, checks it against the reference and writes
  `reference.json` ([export.md](spec/export.md)). `--compression`: 6-bit palettes by
  default; `int8` and `fp16` packages (suffixes `-int8`, `-fp16`) are not covered by the
  tests.
- `transcribe-export references <package>...`: rewrites `reference.json` from a package's
  models, without the checkpoint.
- Dependencies: coremltools 9.0 and PyTorch; the `whisper` extra (openai-whisper) and the
  `parakeet` extra (NVIDIA NeMo, [MODELS-0002](decisions/MODELS-0002-nemo-reference.md))
  for checkpoints, tokenizer assets and the references.

### `transcribe-eval`

`transcribe-eval <package>... [--set librispeech-20|librispeech-long|fleurs-de|fleurs-es|fleurs-fr]
[--language CODE|auto] [--timestamps] [--short-windows] [--reference] [--reference-device D]
[--baseline NAME] [--limit N] [--reports DIR]`: WER, error counts, real-time factor and
tokens per second for each package, and differences against a baseline run with a 95 %
interval; `--reference` runs openai-whisper or NeMo ([evaluation.md](spec/evaluation.md),
[MODELS-0001](decisions/MODELS-0001-eval-method.md)). Dependencies: the `eval` extra
(jiwer, soundfile, openai-whisper); datasets download to `testdata/` on first use.

### `transcribe-power`

`transcribe-power <package>... [--audio a.wav,b.wav] [--loop SECONDS] [--samples N]`:
energy per transcription. Measures idle power, then for each clip and package runs the Rust
`bench --loop` (a release build of the example) and samples CPU, GPU and Neural Engine
power with `powermetrics` (passwordless `sudo`) once it has warmed up; prints ms per
transcription, mean power per unit, joules per transcription, in total and above idle.

### Tests

`uv run pytest` (from the repository root): the package writer, loader and compression on
tiny Core ML models, the host sampler against openai-whisper's logit filters, the host
greedy TDT loop against NeMo's label looping, the splitting, chunking and timestamp rules,
WER and normalization, and an evaluation smoke test when `whisper-tiny.en` and
LibriSpeech are present.
