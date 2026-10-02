# `transcribe-model-darwin` - Speech-to-text models on Apple silicon

`Transcriber` implementations that run model packages exported from Python
(`transcribe-models`) as compiled Core ML models through `transcribe-coreml`, mostly on the
Neural Engine ([REC-0011](../../../docs/decisions/REC-0011-coreml-route.md)). Today: OpenAI
Whisper `tiny.en` to `large-v3-turbo` and `large-v3`, with timestamps; NVIDIA Parakeet TDT
0.6B v2 and v3. The crate is empty on targets other than macOS.

## Layers

### `Whisper`

Implements `transcribe_core::Transcriber` for packages of architecture `whisper`
([whisper-package.md](../../../docs/spec/whisper-package.md)).

- **Construction:** `Whisper::load(dir, WhisperOptions)` or
  `Whisper::from_package(Package, WhisperOptions)`. Loading checks the architecture, the
  Core ML version (`coreml_version` 1) and the file sizes, loads every model on its
  recorded compute units, creates the decoder's state and, with `warmup`, runs every
  encoder length once.
- **`WhisperOptions`:**

  | Field | Default | Meaning |
  |---|---|---|
  | `warmup` | `true` | Run every encoder length and the decoder once while loading. |
  | `short_windows` | `true` | Encode windows shorter than 30 s at 10 or 20 s where the package has those lengths (large-v3 and large-v3-turbo, [REC-0016](../../../docs/decisions/REC-0016-short-window-models.md)). |
  | `compute_units` | `None` | Run every model on these units instead of the package's. |

- **Transcription:** `TranscribeOptions` as in `transcribe-core`. Decoding follows
  `whisper.transcribe` with greedy decoding when `timestamps` is on, and `whisper.decode` in
  fixed 30 s windows when it's off: [whisper-decoding.md](spec/whisper-decoding.md).
- **Errors (`WhisperError`):** `CoreMl`, `Audio` (wrong sample rate), `Package`, `Vocab`,
  `Unsupported` (architecture, Core ML version), `UnsupportedLanguage(code)`,
  `TranslateUnsupported` (English-only checkpoints).
- **Also:** `stats()` (windows, encoder and decoder time and tokens of the last
  transcription), `config()`, `vocab()`.
- `Whisper` is a `Send + Sync` handle to Core ML models; `transcribe` takes `&mut self`.

### `Parakeet`

Implements `transcribe_core::Transcriber` for packages of architecture `parakeet-tdt`
([parakeet-package.md](../../../docs/spec/parakeet-package.md)).

- **Construction:** `Parakeet::load(dir, ParakeetOptions)` or `Parakeet::from_package`.
  Loading checks the architecture and Core ML version (1), loads the models and, with
  `warmup`, runs every audio length once.
- **`ParakeetOptions`:** `warmup` (default `true`), `chunk_samples` (`None`: chunks of the
  largest audio length, 30 s, for longer audio), `compute_units` (`None`).
- **Transcription:** `TranscribeOptions` as in `transcribe-core`; `language` must be one of
  the model's languages and only sets `Transcript::language` (the model detects it);
  `Translate` is an error. Decoding equals NeMo's greedy TDT decoding on audio up to 30 s
  and chunks longer audio at quiet points:
  [parakeet-decoding.md](spec/parakeet-decoding.md).
- **Errors (`ParakeetError`):** `CoreMl`, `Audio`, `Package`, `Vocab`, `Unsupported`,
  `UnsupportedLanguage(code)`, `TranslateUnsupported`.
- **Also:** `stats()`, `tokens(samples)` (tokens with frames and durations), `words`,
  `token_times`, `config()`, `vocab()`.

### `AnyModel`

`AnyModel::load(dir, LoadOptions)` loads a package with the implementation for its
manifest's architecture (`Whisper` or `Parakeet`) and implements `Transcriber` with
`AnyError`, plus `stats()`. `LoadOptions` (`warmup`, `compute_units`) maps to each model's
options.

### `Package`

Reads the [model package format](../../../docs/spec/model-package.md).

- `Package::open(dir)`: reads and validates `manifest.json` (format 2, relative paths, unique
  files, hex hashes, a `coreml` section; packages with MLX weights or graphs are rejected
  and have to be re-exported); touches no other file.
- `model(name)`: a model's entry and its `.mlmodelc` path, sizes checked;
  `load_model(name, function, units)` loads it.
- `files()` and `verify()`: every file of the package, and their sizes and SHA-256 hashes,
  for after a download.
- `config::<T>()`, `vocabulary(kind)`: the architecture's config and vocabulary.

`ComputeUnits` is `transcribe_coreml::ComputeUnits`, re-exported.

## Application

### Examples

- `examples/transcribe.rs`: transcribes a 16 kHz WAV file with any package (`AnyModel`) and
  prints timestamped segments (`--language`, `--translate`, `--no-timestamps`,
  `--units cpu|gpu|ane|all`).
- `examples/bench.rs`: per package (on its compute units, or `--units` for every model),
  size, load time, process footprint after loading and its peak, encoder ms per window,
  decoder ms per token and real-time factor per clip, as a Markdown table. It prints the
  machine class first ([REC-L-0003](../../../docs/lessons/REC-L-0003-measurement-noise.md)).
  `--loop SECONDS` transcribes one clip repeatedly for power measurements
  (`transcribe-power`).

### Distributing an app

Packages need macOS 15 and nothing in the bundle: Core ML is part of the OS, and the
binary links only system frameworks. The first load of a package on a machine compiles each
Neural Engine model (10–30 s for Parakeet or Whisper large-v3); load models in the
background with a progress indicator
([REC-L-0004](../../../docs/lessons/REC-L-0004-ane-compile-cache.md)).

Models are data, not code, so they don't have to ship in the bundle. Download packages into
e.g. `~/Library/Application Support/<app>/models/`, check them with `Package::verify()`,
and load them with `AnyModel::load` ([model-package.md](../../../docs/spec/model-package.md#distribution)).

### Tests

`cargo test` runs the Whisper and Parakeet tests on the exported packages in `models/`
selected by `TRANSCRIBE_TEST_MODELS` (comma-separated names or globs, default
`whisper-tiny.en-coreml,parakeet-tdt-0.6b-v3-coreml`; `*` for all) and skips them when
none are exported ([REC-0005](../../../docs/decisions/REC-0005-test-budget.md)). Each
package's `reference.json` must be reproduced token for token.
