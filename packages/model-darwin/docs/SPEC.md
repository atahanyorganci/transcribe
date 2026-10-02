# `transcribe-model-darwin` - Speech-to-text models on Apple silicon

`Transcriber` implementations that run model packages exported from Python
(`transcribe-model-mlx`): MLX packages as MLX graphs through `transcribe-mlx`, and Core ML
packages through `transcribe-coreml` (Neural Engine), chosen by the package
([REC-0011](../../../docs/decisions/REC-0011-coreml-route.md)). Today: OpenAI Whisper, every
size from `tiny` to `large-v3`, in float32, float16, bfloat16 and 8/4-bit quantized weights,
with timestamps, and on Core ML; NVIDIA Parakeet TDT 0.6B v2 and v3 on the GPU, and v3 on
Core ML. The crate is empty on targets other than macOS.

## Layers

### `Whisper`

Implements `transcribe_core::Transcriber` for packages of architecture `whisper`
([whisper-package.md](../../../docs/spec/whisper-package.md)).

- **Construction:** `Whisper::load(dir, WhisperOptions)` or
  `Whisper::from_package(Package, WhisperOptions)`. Loading checks the architecture, the
  graph version (2) and the file sizes, reads every weight into memory, compiles the graphs
  (GPU) and warms them up, all on the MLX thread. A Core ML package (`coreml_version` 1)
  instead loads its models on their recorded compute units, creates the decoder's state and
  runs every encoder length once; no MLX work happens.
- **`WhisperOptions`:**

  | Field | Default | Meaning |
  |---|---|---|
  | `device` | `Gpu` | The package must have graphs for it (`Package::devices`). |
  | `compile` | `true` | Fused kernels; honoured on the GPU only ([DARWIN-0001](decisions/DARWIN-0001-gpu-only-compile.md)). |
  | `warmup` | `true` | Run every encoder length and decoder trace once while loading. |
  | `short_windows` | `true` | Encode windows shorter than 30 s at 10 or 20 s where the package has those lengths (Core ML: large-v3 and large-v3-turbo, [REC-0016](../../../docs/decisions/REC-0016-short-window-models.md)). |
  | `cache_limit` | `Some(128 MiB)` | Caps MLX's buffer cache, process-wide ([DARWIN-0002](decisions/DARWIN-0002-memory-defaults.md)). |
  | `track_memory` | `false` | Record peak memory per phase in `Stats` (benchmarks). |
  | `compute_units` | `None` | Core ML packages: run every model on these units instead of the package's. |

  `device`, `compile`, `cache_limit` and `track_memory` apply to MLX packages only.
- **Transcription:** `TranscribeOptions` as in `transcribe-core`. Decoding follows
  `whisper.transcribe` with greedy decoding when `timestamps` is on, and `whisper.decode` in
  fixed 30 s windows when it's off: [whisper-decoding.md](spec/whisper-decoding.md).
- **Errors (`WhisperError`):** `Mlx`, `CoreMl`, `Audio` (wrong sample rate), `Package`, `Vocab`,
  `Unsupported` (architecture, graph version, dtype), `UnsupportedLanguage(code)`,
  `TranslateUnsupported` (English-only checkpoints).
- **Also:** `stats()` (windows, encoder and decoder time, tokens, peak memory of the last
  transcription), `release_memory()` (returns MLX's buffer cache), `config()`, `vocab()`.
- `Whisper` is a `Send + Sync` handle to state on the MLX thread, or to Core ML models;
  `transcribe` takes `&mut self`. `runtime()` says which.

### `Parakeet`

Implements `transcribe_core::Transcriber` for packages of architecture `parakeet-tdt`
([parakeet-package.md](../../../docs/spec/parakeet-package.md)): MLX packages on the GPU
only ([REC-0014](../../../docs/decisions/REC-0014-parakeet-precisions.md)), or Core ML
packages.

- **Construction:** `Parakeet::load(dir, ParakeetOptions)` or `Parakeet::from_package`.
  Loading checks the architecture and graph version (1), reads the weights, compiles the
  graphs and warms up the audio lengths up to 30 s. A Core ML package (`coreml_version` 1)
  loads its models and runs every bucket once.
- **`ParakeetOptions`:** `compile` (default `true`), `warmup` (`true`), `track_memory`
  (`false`), `cache_limit` (`Some(128 MiB)`), `chunk_samples` (`None`: chunks of the largest
  traced length, 120 s on MLX and 30 s on Core ML, for longer audio), `compute_units`
  (`None`; Core ML packages).
- **Transcription:** `TranscribeOptions` as in `transcribe-core`; `language` must be one of
  the model's languages and only sets `Transcript::language` (the model detects it);
  `Translate` is an error. Decoding equals NeMo's greedy TDT decoding on audio up to 120 s:
  [parakeet-decoding.md](spec/parakeet-decoding.md).
- **Errors (`ParakeetError`):** `Mlx`, `CoreMl`, `Audio`, `Package`, `Vocab`, `Unsupported`,
  `UnsupportedLanguage(code)`, `TranslateUnsupported`.
- **Also:** `stats()`, `release_memory()`, `tokens(samples)` (tokens with frames and
  durations), `words`, `token_times`, `config()`, `vocab()`.

### `AnyModel`

`AnyModel::load(dir, LoadOptions)` loads a package with the implementation for its
manifest's architecture (`Whisper` or `Parakeet`) and implements `Transcriber` with
`AnyError`, plus `stats()` and `release_memory()`. `LoadOptions` (`device`, `compile`,
`warmup`, `track_memory`, `cache_limit`, `compute_units`) maps to each model's options; an
MLX Parakeet package on the CPU is an error.

### `Package`

Reads the [model package format](../../../docs/spec/model-package.md).

- `Package::open(dir)`: reads and validates `manifest.json` (format 2, relative paths, unique
  files, hex hashes; MLX weights or Core ML models, not both); touches no other file.
- `runtime()`: `Mlx` or `CoreMl`. For Core ML packages: `coreml()` (the section),
  `coreml_model(name)` (a model and its `.mlmodelc` path, sizes checked), `coreml_files()`
  and `verify_coreml()`. The MLX methods below fail on Core ML packages.
- `graph_set(device)` / `devices()`: the graph set for the linked MLX's major.minor version
  and a device, and the devices whose graphs are on disk.
- `verify(device)`: size and SHA-256 of every file the device needs, for after a download.
- `load(device, compile)`: loads the weights and binds them to every graph (on the MLX
  thread). Checks sizes; reads all weights, so files can be replaced afterwards.
- `config::<T>()`, `vocabulary(kind)`: the architecture's config and vocabulary.

## Application

### Examples

- `examples/transcribe.rs`: transcribes a 16 kHz WAV file with any package (`AnyModel`) and
  prints timestamped segments (`--language`, `--translate`, `--no-timestamps`, `--cpu`,
  `--no-compile`).
- `examples/bench.rs`: per package and device (or Core ML compute units, `--units`), size,
  load time, process footprint after loading and its peak, MLX memory by phase, encoder ms
  per window, decoder ms per token and real-time factor per clip, as a Markdown table. It
  prints the machine class first ([REC-L-0003](../../../docs/lessons/REC-L-0003-measurement-noise.md)).
  `--loop SECONDS` transcribes one clip repeatedly for power measurements
  (`transcribe-power`).

Both call `transcribe_mlx::runtime::limit_command_buffers` at the start of `main`, as apps
should.

### Distributing an app

The binary links `@rpath/libmlx.dylib`. Ship MLX inside the bundle and use a relative rpath:

```
App.app/Contents/
  MacOS/app                       linked with -Wl,-rpath,@executable_path/../Frameworks
  Frameworks/libmlx.dylib  libjaccl.dylib  mlx.metallib   (from $MLX_DIR/lib; metallib next to libmlx)
  Resources/models/whisper-<name>/   (optional: bundle a default model, download the rest)
```

Then remove Nix store references (`otool -L` must show only `/usr/lib`, `/System` and
`@rpath`), re-sign inside-out with your Developer ID and the hardened runtime, and notarize.
No compiler or Xcode is needed at run time, because graphs are compiled on the GPU only.
Core ML packages need macOS 15 and nothing in the bundle: Core ML is part of the OS. Their
first load on a machine compiles each Neural Engine model (10–30 s for Parakeet or Whisper
large-v3); load them in the background with a progress indicator
([REC-L-0004](../../../docs/lessons/REC-L-0004-ane-compile-cache.md)).

Models are data, not code, so they don't have to ship in the bundle. Download packages into
e.g. `~/Library/Application Support/<app>/models/`, check them with
`Package::verify(device)`, and load them with `Whisper::load`. Graphs only work with the MLX
minor version that exported them; when the app upgrades MLX, download the new graph set and
keep the weights ([model-package.md](../../../docs/spec/model-package.md#distribution)).

### Tests

`cargo test` runs the Whisper and Parakeet tests on the exported packages in `models/`
selected by `TRANSCRIBE_TEST_MODELS` (comma-separated names or globs, default
`whisper-tiny*,parakeet-tdt-0.6b-v2-q8,parakeet-tdt-0.6b-v3-coreml`; `*` for all) and skips them when none are exported ([REC-0005](../../../docs/decisions/REC-0005-test-budget.md)).
