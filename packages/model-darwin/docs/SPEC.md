# `transcribe-model-darwin` - Speech-to-text models on Apple silicon

`Transcriber` implementations that run model packages exported from Python
(`transcribe-model-mlx`) as MLX graphs through `transcribe-mlx`. Today: OpenAI Whisper, every
size from `tiny` to `large-v3`, in float32, float16, bfloat16 and 8/4-bit quantized weights,
with timestamps; and NVIDIA Parakeet TDT 0.6B v2 and v3 on the GPU. The crate is empty on
targets other than macOS.

## Layers

### `Whisper`

Implements `transcribe_core::Transcriber` for packages of architecture `whisper`
([whisper-package.md](../../../docs/spec/whisper-package.md)).

- **Construction:** `Whisper::load(dir, WhisperOptions)` or
  `Whisper::from_package(Package, WhisperOptions)`. Loading checks the architecture, the
  graph version (2) and the file sizes, reads every weight into memory, compiles the graphs
  (GPU) and warms them up, all on the MLX thread.
- **`WhisperOptions`:**

  | Field | Default | Meaning |
  |---|---|---|
  | `device` | `Gpu` | The package must have graphs for it (`Package::devices`). |
  | `compile` | `true` | Fused kernels; honoured on the GPU only ([DARWIN-0001](decisions/DARWIN-0001-gpu-only-compile.md)). |
  | `warmup` | `true` | Run every encoder length and decoder trace once while loading. |
  | `short_windows` | `true` | Encode windows shorter than 30 s at 10 or 20 s ([REC-0009](../../../docs/decisions/REC-0009-short-windows.md)). |
  | `cache_limit` | `Some(128 MiB)` | Caps MLX's buffer cache, process-wide ([DARWIN-0002](decisions/DARWIN-0002-memory-defaults.md)). |
  | `track_memory` | `false` | Record peak memory per phase in `Stats` (benchmarks). |
- **Transcription:** `TranscribeOptions` as in `transcribe-core`. Decoding follows
  `whisper.transcribe` with greedy decoding when `timestamps` is on, and `whisper.decode` in
  fixed 30 s windows when it's off: [whisper-decoding.md](spec/whisper-decoding.md).
- **Errors (`WhisperError`):** `Mlx`, `Audio` (wrong sample rate), `Package`, `Vocab`,
  `Unsupported` (architecture, graph version, dtype), `UnsupportedLanguage(code)`,
  `TranslateUnsupported` (English-only checkpoints).
- **Also:** `stats()` (windows, encoder and decoder time, tokens, peak memory of the last
  transcription), `release_memory()` (returns MLX's buffer cache), `config()`, `vocab()`.
- `Whisper` is a `Send + Sync` handle to state on the MLX thread; `transcribe` takes
  `&mut self`.

### `Parakeet`

Implements `transcribe_core::Transcriber` for packages of architecture `parakeet-tdt`
([parakeet-package.md](../../../docs/spec/parakeet-package.md)), on the GPU only
([REC-0014](../../../docs/decisions/REC-0014-parakeet-precisions.md)).

- **Construction:** `Parakeet::load(dir, ParakeetOptions)` or `Parakeet::from_package`.
  Loading checks the architecture and graph version (1), reads the weights, compiles the
  graphs and warms up the audio lengths up to 30 s.
- **`ParakeetOptions`:** `compile` (default `true`), `warmup` (`true`), `track_memory`
  (`false`), `cache_limit` (`Some(128 MiB)`), `chunk_samples` (`None`: chunks of the largest
  traced length, 120 s, for longer audio).
- **Transcription:** `TranscribeOptions` as in `transcribe-core`; `language` must be one of
  the model's languages and only sets `Transcript::language` (the model detects it);
  `Translate` is an error. Decoding equals NeMo's greedy TDT decoding on audio up to 120 s:
  [parakeet-decoding.md](spec/parakeet-decoding.md).
- **Errors (`ParakeetError`):** `Mlx`, `Audio`, `Package`, `Vocab`, `Unsupported`,
  `UnsupportedLanguage(code)`, `TranslateUnsupported`.
- **Also:** `stats()`, `release_memory()`, `tokens(samples)` (tokens with frames and
  durations), `words`, `token_times`, `config()`, `vocab()`.

### `AnyModel`

`AnyModel::load(dir, LoadOptions)` loads a package with the implementation for its
manifest's architecture (`Whisper` or `Parakeet`) and implements `Transcriber` with
`AnyError`, plus `stats()` and `release_memory()`. `LoadOptions` (`device`, `compile`,
`warmup`, `track_memory`, `cache_limit`) maps to each model's options; Parakeet on the CPU is
an error.

### `Package`

Reads the [model package format](../../../docs/spec/model-package.md).

- `Package::open(dir)`: reads and validates `manifest.json` (format 2, relative paths, unique
  files, hex hashes); touches no other file.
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
- `examples/bench.rs`: per package and device, size, load time, memory by phase, encoder ms
  per window, decoder ms per token and real-time factor per clip, as a Markdown table. It
  prints the machine class first ([REC-L-0003](../../../docs/lessons/REC-L-0003-measurement-noise.md)).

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

Models are data, not code, so they don't have to ship in the bundle. Download packages into
e.g. `~/Library/Application Support/<app>/models/`, check them with
`Package::verify(device)`, and load them with `Whisper::load`. Graphs only work with the MLX
minor version that exported them; when the app upgrades MLX, download the new graph set and
keep the weights ([model-package.md](../../../docs/spec/model-package.md#distribution)).

### Tests

`cargo test` runs the Whisper and Parakeet tests on the exported packages in `models/`
selected by `TRANSCRIBE_TEST_MODELS` (comma-separated names or globs, default
`whisper-tiny*,parakeet-tdt-0.6b-v2-q8`; `*` for all) and skips them when none are exported ([REC-0005](../../../docs/decisions/REC-0005-test-budget.md)).
