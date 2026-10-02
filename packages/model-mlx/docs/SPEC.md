# `transcribe-model-mlx` - MLX models, exporters and evaluation

The Python side of the repository: speech models implemented in MLX, exported as
[model packages](../../../docs/spec/model-package.md) that `transcribe-model-darwin` runs
from Rust, verified against the reference implementation, and evaluated by word error rate.
It also converts PyTorch ports of the models to Core ML (`coreml`, the `coreml` extra) for
Core ML packages.
It is a member of the repository's uv workspace and pins the MLX that the Rust side links
(`mlx==0.32.3`), because graphs are specific to an MLX minor version.

## API

- **`transcribe_model_mlx.package`:** the package format.
  - `write(out, name=, architecture=, license=, source=, config=, vocabulary=, weights=,
    graphs=, devices=, dtype=, quantization=)`: writes a package and returns its manifest.
    `Graph(name, fn, args)` takes one example input tuple or a list of them (several traces
    in one file). Graphs are exported with every weight as a keyword argument; a file above
    1 MiB per trace means the graph captured weights and is rejected. Weights are sharded
    at 2 GB.
  - `load_weights(out)`, `load_graphs(out, device, compile=False)`: a package's graphs bound
    to its weights, `fn(*args)`. Compiled graphs round like the Rust runtime on the GPU.
- **`transcribe_model_mlx.models.<arch>`:** MLX implementations with mlx and numpy only;
  no PyTorch. `models.whisper`: `Model`, `Dims`, `Quantization`, the `encoder`, `decoder`
  and `sample` functions, `fuse_weights`, `AUDIO_BUCKETS`, `PROMPT_TOKENS`.
  `models.parakeet`: `Model`, `Dims`, the `log_mel`, `subsample`, `conformer`, `encoder`,
  `predict` and `decode_steps` functions, `AUDIO_BUCKETS`, `DECODE_STEPS`.
- **`transcribe_model_mlx.decode.<arch>`:** Python twins of the Rust decoders, used for
  verification and evaluation. `decode.whisper.Whisper(dir, device, compile=None,
  short_windows=True)` follows
  [whisper-decoding.md](../../model-darwin/docs/spec/whisper-decoding.md) and
  `decode.parakeet.Parakeet(dir, compile=True)` (GPU)
  [parakeet-decoding.md](../../model-darwin/docs/spec/parakeet-decoding.md), step for step.
- **`transcribe_model_mlx.coreml`:** Core ML packages
  ([coreml-export.md](spec/coreml-export.md)).
  - `coreml.package`: `write(out, …, models=[Model(name, package, compute_units,
    functions, compression)])` compiles `.mlpackage`s into a Core ML package;
    `save_multifunction`; `compress(package, out, compression, palettes)` with
    `COMPRESSION` and `KMeansPalettes` (cached k-means for multifunction models); `load(dir, name, function, compute_units)` returns a `Runner`,
    whose `predict` keeps every input alive
    ([MODEL-MLX-L-0002](lessons/MODEL-MLX-L-0002-coremltools-inputs.md)).
  - `coreml.parakeet`, `coreml.whisper`: the PyTorch modules converted, `export(name,
    root, …)`, `write_references(out)`, and `Parakeet`/`Whisper`, the Python twins of the
    Rust Core ML decoders (subclasses of the `decode` twins); `coreml.whisper.sample` is
    the host sampler.
- **`transcribe_model_mlx.eval`:** datasets, WER and runners
  ([evaluation.md](spec/evaluation.md)).
- **`transcribe_model_mlx.paths`:** `repo_root()` (the directory whose `pyproject.toml`
  declares the uv workspace), `models_dir()`.

Exported packages go to `<repo>/models/` and test audio to `<repo>/testdata/`, both
gitignored and shared with the Rust tests ([REC-0003](../../../docs/decisions/REC-0003-repo-layout.md)).

## Application

All four are console scripts installed by `uv sync` and run from anywhere in the
repository. Every run is sized to finish within 10 minutes on the development machine
([REC-0005](../../../docs/decisions/REC-0005-test-budget.md)).

### `transcribe-export`

- `transcribe-export whisper <checkpoint>... [--device gpu,cpu] [--out DIR] [--dtype
  float32|float16|bfloat16] [--bits 4|8] [--group-size 32|64|128] [--keep-embedding]`:
  converts OpenAI checkpoints, writes `models/whisper-<checkpoint><suffix>`, verifies the
  export against PyTorch and writes `reference.json`
  ([whisper-export.md](spec/whisper-export.md)). Devices default to GPU and CPU, and to GPU
  only for quantized exports ([REC-0006](../../../docs/decisions/REC-0006-quantization.md)).
- `transcribe-export parakeet <checkpoint>... [--out DIR] [--dtype …] [--bits 4|8]
  [--group-size …]`: converts NVIDIA Parakeet TDT checkpoints (`tdt-0.6b-v2`,
  `tdt-0.6b-v3`), writes `models/parakeet-<checkpoint><suffix>` with GPU graphs, verifies it
  against NeMo and writes `reference.json` ([parakeet-export.md](spec/parakeet-export.md),
  [REC-0014](../../../docs/decisions/REC-0014-parakeet-precisions.md)).
- `transcribe-export whisper|parakeet <checkpoint>... --coreml [--compression
  fp16|int8|pal6]`: writes a Core ML package `models/<arch>-<checkpoint>-coreml<suffix>`
  instead, verified against the reference by word error rate; `--compression` sets the
  weights of Whisper's encoder and decoder or Parakeet's encoder: 6-bit palettes by
  default, `-int8` or `-fp16` packages otherwise ([coreml-export.md](spec/coreml-export.md)).
- `transcribe-export references <package>...`: rewrites `reference.json` from a package's
  graphs or Core ML models, without the checkpoint (either architecture).
- Dependencies: the `whisper` extra (openai-whisper, which brings PyTorch) and the
  `parakeet` extra (NVIDIA NeMo, [MODEL-MLX-0002](decisions/MODEL-MLX-0002-nemo-reference.md))
  for checkpoints, tokenizer assets and the references; the `coreml` extra (coremltools
  9.0) for `--coreml`.

### `transcribe-eval`

`transcribe-eval <package>... [--set librispeech-20|librispeech-long|fleurs-de|fleurs-es|fleurs-fr] [--device gpu|cpu]
[--language CODE|auto] [--timestamps] [--short-windows] [--reference] [--reference-device D]
[--baseline NAME] [--limit N] [--reports DIR]`: WER, error counts, real-time factor and
tokens per second for each package of either architecture, and differences against a
baseline run with a 95 % interval; `--reference` runs openai-whisper or NeMo ([evaluation.md](spec/evaluation.md),
[MODEL-MLX-0001](decisions/MODEL-MLX-0001-eval-method.md)). Dependencies: the `eval` extra
(jiwer, soundfile, openai-whisper); datasets download to `testdata/` on first use.

### `transcribe-power`

`transcribe-power <package>... [--audio a.wav,b.wav] [--loop SECONDS] [--samples N]`:
energy per transcription of MLX or Core ML packages. Measures idle power, then for each
clip and package runs the Rust `bench --loop` (a release build of the example) and samples
CPU, GPU and Neural Engine power with `powermetrics` (passwordless `sudo`) once it has
warmed up; prints ms per transcription, mean power per unit, joules per transcription, in
total and above idle.

### `transcribe-profile`

`transcribe-profile whisper [--dims large-v3|large-v3-turbo|medium] [--dtype …] [--bits 4|8]
[--group-size …] [--part decoder|encoder|both]`: times the parts of a decoder step and an
encoder window with random weights of the real shapes, next to the machine's measured
bandwidth and compute ceilings. No package needed.

### Tests

`uv run pytest` (from the repository root): the package writer and reader on synthetic
packages, the Whisper sampler against openai-whisper's logit filters, the Parakeet decoder
steps against NeMo's label looping, the splitting, chunking and timestamp rules, WER and
normalization, and an evaluation smoke test when `whisper-tiny.en` and LibriSpeech are
present.
