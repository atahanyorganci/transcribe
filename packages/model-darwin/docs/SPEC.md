# `transcribe-model-darwin` - Speech-to-text models on Apple silicon

`Transcriber` implementations that run model packages exported from Python
(`transcribe-models`) as compiled Core ML models through `transcribe-coreml`, mostly on the
Neural Engine ([REC-0017](../../../docs/decisions/REC-0017-coreml-only.md)). Today: OpenAI
Whisper `tiny.en` to `large-v3-turbo` and `large-v3`, with timestamps; NVIDIA Parakeet TDT
0.6B v2 and v3; NVIDIA Nemotron 3.5 ASR and Parakeet realtime EOU, offline and streamed;
Cohere Transcribe. The crate is empty on targets other than macOS.

## Layers

### `Whisper`

Implements `transcribe_core::Transcriber` for packages of architecture `whisper`
([whisper-package.md](../../../docs/spec/whisper-package.md)).

- **Construction:** `Whisper::load(dir, WhisperOptions)` or
  `Whisper::from_package(Package, WhisperOptions)`. Loading checks the architecture, the
  Core ML version (`coreml_version` 1, 2 or 3) and the file sizes, loads the decoder (and
  the `prompt` model of version 3 multilingual packages) on their recorded compute units,
  creates the decoder's state and, with `warmup`, runs every encoder length once; encoder
  lengths load as [input lengths](#input-lengths) says.
- **`WhisperOptions`:**

  | Field | Default | Meaning |
  |---|---|---|
  | `warmup` | `true` | Run every encoder length and the decoder once while loading (Core ML compiles each); without it, lengths load at first use. |
  | `short_windows` | `true` | Encode windows shorter than 30 s at 10 or 20 s where the package has those lengths (large-v3 and large-v3-turbo, [REC-0016](../../../docs/decisions/REC-0016-short-window-models.md)). |
  | `compute_units` | `None` | Run every model on these units instead of the package's. |
  | `boost` | `true` | Keep one CPU core busy while transcribing, from shortly before the encoder ends, so the CPU's share of the work runs at high clocks after idle; skipped once decoder steps are known to take more than 8 ms (large-v3) ([DARWIN-0003](decisions/DARWIN-0003-cpu-boost.md)). |
  | `loaded_lengths` | `1` | Encoder lengths kept loaded at once ([input lengths](#input-lengths)). |

- **Transcription:** `TranscribeOptions` as in `transcribe-core`. Decoding follows
  `whisper.transcribe` with greedy decoding when `timestamps` is on, and `whisper.decode` in
  fixed 30 s windows when it's off: [whisper-decoding.md](spec/whisper-decoding.md).
- **Errors (`WhisperError`):** `CoreMl`, `Audio` (wrong sample rate), `Package`, `Vocab`,
  `Unsupported` (architecture, Core ML version), `UnsupportedLanguage(code)`,
  `TranslateUnsupported` (English-only checkpoints).
- **Also:** `stats()` (windows, front-end, encoder and decoding time, decoder calls and
  the time inside them, and tokens of the last transcription), `config()`, `vocab()`.
- `Whisper` is a `Send + Sync` handle to Core ML models; `transcribe` takes `&mut self`.

### `Parakeet`

Implements `transcribe_core::Transcriber` for packages of architecture `parakeet-tdt`
([parakeet-package.md](../../../docs/spec/parakeet-package.md)).

- **Construction:** `Parakeet::load(dir, ParakeetOptions)` or `Parakeet::from_package`.
  Loading checks the architecture and Core ML version (1, 2 or 3), loads the decoder step (a
  Core ML model, or version 3's int8 weights, run natively:
  [native-decoder.md](../../../docs/spec/native-decoder.md)) and, with `warmup`, runs every
  audio length once; audio lengths load as [input lengths](#input-lengths) says.
- **`ParakeetOptions`:** `warmup` (default `true`), `chunk_samples` (`None`: chunks of the
  largest audio length, 30 s, for longer audio), `compute_units` (`None`), `boost` (`true`,
  as Whisper's), `loaded_lengths` (`1`, [input lengths](#input-lengths)).
- **Transcription:** `TranscribeOptions` as in `transcribe-core`; `language` must be one of
  the model's languages and only sets `Transcript::language` (the model detects it);
  `Translate` is an error. Decoding equals NeMo's greedy TDT decoding on audio up to 30 s
  and chunks longer audio at quiet points:
  [parakeet-decoding.md](spec/parakeet-decoding.md).
- **Errors (`ParakeetError`):** `CoreMl`, `Audio`, `Package`, `Vocab`, `Unsupported`,
  `UnsupportedLanguage(code)`, `TranslateUnsupported`.
- **Also:** `stats()`, `tokens(samples)` (tokens with frames and durations), `words`,
  `token_times`, `config()`, `vocab()`.

### `Nemotron`

Implements `transcribe_core::Transcriber` and `StreamingTranscriber` for packages of
architecture `nemotron-rnnt`, NVIDIA's cache-aware RNN-T models: Nemotron 3.5 ASR and
Parakeet realtime EOU ([nemotron-package.md](../../../docs/spec/nemotron-package.md),
[REC-0019](../../../docs/decisions/REC-0019-nemotron-offline.md),
[REC-0021](../../../docs/decisions/REC-0021-cache-aware-streams.md)).

- **Construction:** `Nemotron::load(dir, NemotronOptions)` or `Nemotron::from_package`.
  Loading checks the architecture and Core ML version (2 or 3), loads the models of the offline
  windows and, with `warmup`, runs every window size once. A stream's window loads (and,
  with `warmup`, runs once) when a stream first uses it. Packages of
  [REC-0032](../../../docs/decisions/REC-0032-one-length.md) have one window, one chunk of
  the offline context, for files and streams.
- **`NemotronOptions`:** `warmup` (default `true`), `compute_units` (`None`), `boost`
  (`true`, as Whisper's; per window, streamed or not).
- **Transcription:** `TranscribeOptions` as in `transcribe-core`; `language` is a code of
  `ModelInfo::languages` or a locale (`de-DE`), and `None` lets Nemotron detect it
  (`Transcript::language` is then the detected one; Parakeet realtime EOU is English).
  Audio of any length is encoded in windows that carry the encoder's caches, so it decodes
  like NeMo's whole-utterance transcription; `Translate` is an error:
  [nemotron-decoding.md](spec/nemotron-decoding.md).
- **Streams (`stream`, `NemotronStream`):** windows of one attention chunk with the
  context closest to `StreamOptions::latency` among the package's `streams` (Nemotron:
  1,120 ms; Parakeet realtime EOU: 160 ms; version 2 Nemotron packages also 80, 320 and 560
  ms), encoded as their audio arrives. Tokens are never
  revised: a segment commits once its end is decided (a sentence end followed by a new
  word, or an utterance end), and the tokens after it are the tentative segment. Parakeet
  realtime EOU sets `end_of_utterance` at each `<EOU>` and restarts at the next chunk.
- **Errors (`NemotronError`):** `CoreMl`, `Audio`, `Package`, `Vocab`, `Unsupported`,
  `UnsupportedLanguage(code)`, `TranslateUnsupported`.
- **Also:** `stats()` (of the last transcription or finished stream), `tokens(samples,
  language)` (tokens with frames, language tags and utterance ends included), `detected`,
  `token_times`, `config()` (with the window plans, `Config::windows`, `Planner`, and
  `Config::stream_context`), `vocab()`.

### `Cohere`

Implements `transcribe_core::Transcriber` for packages of architecture `cohere-asr`
([cohere-package.md](../../../docs/spec/cohere-package.md),
[REC-0020](../../../docs/decisions/REC-0020-cohere-transcribe.md)).

- **Construction:** `Cohere::load(dir, CohereOptions)` or `Cohere::from_package`. Loading
  checks the architecture and Core ML version (1 or 2), loads the decoder, creates its state
  and, with `warmup`, runs every audio length (front end, encoder segments, prompt) once;
  audio lengths load as [input lengths](#input-lengths) says (Cohere Transcribe keeps them
  all).
- **`CohereOptions`:** `warmup` (default `true`), `compute_units` (`None`), `boost` (`true`,
  as Whisper's), `loaded_lengths` (`1`, [input lengths](#input-lengths)).
- **Transcription:** `TranscribeOptions` as in `transcribe-core`; `language` is one of the
  14 languages, and `None` means English (the model can't detect it). Audio over 30 s is
  chunked as the reference does; one segment per chunk (no timestamps); `Translate` is an
  error: [cohere-decoding.md](spec/cohere-decoding.md).
- **Errors (`CohereError`):** `CoreMl`, `Audio`, `Package`, `Vocab`, `Unsupported`,
  `UnsupportedLanguage(code)`, `TranslateUnsupported`.
- **Also:** `stats()`, `config()` (with the chunk plan, `Config::chunks`), `vocab()`.

### Streams

Every model implements `transcribe_core::StreamingTranscriber`
([REC-0012](../../../docs/decisions/REC-0012-streaming-api.md)):

- `Nemotron` natively (`NemotronStream`, [above](#nemotron)): text lags the audio by its
  chunk, and committed segments are final at sentence or utterance ends.
- `Whisper`, `Parakeet` and `Cohere` by re-transcription (`Stream<'a> = Retranscribe<'a,
  Self>`): the audio after the last commit is transcribed again, with timestamps, once per
  `latency` of new audio (default 1 s), and a segment commits when the next pass agrees on
  it. A pass costs a transcription of the uncommitted audio. Cohere has no timestamps (one
  segment per 35 s chunk), so its streams commit nothing before a chunk boundary.

### `AnyModel`

### Input lengths

Whisper and Parakeet have one Core ML function per input length, and on the Neural Engine
each holds its own copy of the weights and its own output buffers
([DARWIN-0004](decisions/DARWIN-0004-lazy-functions.md),
[DARWIN-0005](decisions/DARWIN-0005-one-loaded-length.md)); Cohere, Nemotron and Parakeet
realtime EOU packages have one length
([REC-0032](../../../docs/decisions/REC-0032-one-length.md)). With `warmup`, loading runs
every length once, longest first, so that Core ML compiles each. A model keeps at most
`loaded_lengths` lengths loaded (default 1; `ParakeetOptions`, `WhisperOptions`,
`CohereOptions`, `LoadOptions`): a transcription or `prepare` at another length drops the
least recently used and loads its own from the compile cache (0.15–0.9 s; an app that calls
`prepare` when recording starts, as REC-0027 asks, hides it). That needs the package's
Neural Engine functions to fit Core ML's compile cache together (each Neural Engine model's
files times its functions, at most 3 GiB); packages that don't (version 2 Cohere, 4.5 GiB)
keep every length loaded. Without `warmup`, lengths load when first needed.

Every model implements `Transcriber::prepare(duration)`
([REC-0027](../../../docs/decisions/REC-0027-prepare.md)) by running the front end and
encoder of the input length `duration` maps to on silence and one decoder step (Nemotron:
an offline transcription of that much silence), which loads that length if it isn't and
wakes its Neural Engine functions; transcripts don't change.

`AnyModel::load(dir, LoadOptions)` loads a package with the implementation for its
manifest's architecture (`Whisper`, `Parakeet`, `Nemotron` or `Cohere`) and implements
`Transcriber` and `StreamingTranscriber` with `AnyError` (streams are `AnyStream`), plus
`stats()` and `streams_natively()`. `LoadOptions` (`warmup`, `compute_units`, `boost`,
`loaded_lengths`) maps to each model's options.

`profile::start()` and `profile::finish()` record, on the calling thread, the time of each
step of the pipelines between them as named spans (`frontend.input`, `frontend.predict`,
`encoder.load`, `encoder.predict`, `encoder.handover`, `decoder.predict` (a Core ML decoder
call, or the native step's prediction network), `decoder.joint` (the native step's joint),
`decoder.sample`, …), each with
its total and count; off, a span costs a thread-local check.

### `Package`

Reads the [model package format](../../../docs/spec/model-package.md).

- `Package::open(dir)`: reads and validates `manifest.json` (format 3, relative paths,
  unique files, hex hashes, at least one model; other formats are rejected and have to be
  re-exported); touches no other file.
- `model(name)`: a model's entry and its `.mlmodelc` path, sizes checked;
  `load_model(name, function, units)` loads it.
- `files()` and `verify()`: every file of the package (notices included), and their sizes
  and SHA-256 hashes, for after a download.
- `config::<T>()`, `vocabulary(kind)`: the architecture's config and vocabulary.

`ComputeUnits` is `transcribe_coreml::ComputeUnits`, re-exported.

## Application

### Examples

Transcribing a file is the `transcribe` command's job (`packages/cli`, which replaced
`examples/transcribe.rs`); the examples measure and stream.

- `examples/bench.rs`: per package (on its compute units, or `--units` for every model),
  size, load time, process footprint and Neural Engine memory after loading and their
  peaks, front-end and encoder ms per window, decoder ms per call, decoder calls per token
  and host ms per call, and the time and real-time factor per clip or clip set (a directory
  of WAV files, e.g. `testdata/dictation`; total, median and 90th percentile), as Markdown
  tables. `--idle SECONDS` sleeps before every timed run, as a dictation app transcribes
  after the model sat idle
  ([REC-L-0005](../../../docs/lessons/REC-L-0005-idle-clocks.md)). It prints the machine
  class first ([REC-L-0003](../../../docs/lessons/REC-L-0003-measurement-noise.md)).
  `--loop SECONDS` transcribes one clip, or a set's clips in turn, repeatedly for power
  measurements (`transcribe-power`).
- `examples/profile.rs`: the `profile` spans per package as a table (ms per clip, calls,
  µs per call, share), over the dictation clips or `--audio`, fastest of `--runs` after
  `--idle` seconds.
- `examples/plan.rs`: where Core ML plans to run each model's operations
  (`transcribe_coreml::compute_plan`) on the package's compute units or `--units`: operations
  and estimated cost per device and the operators planned for the CPU, per model (and per
  function with `--all-functions`); `--operators` adds every operator's count and estimated
  cost share, costliest first. Planning a Neural Engine model compiles it: the executable's
  compile cache (`~/Library/Caches/plan`) grew to 8.1 GB with `--all-functions` over four
  packages, and can be deleted.
- `examples/stream.rs`: streams a 16 kHz WAV file through any package as if it were live
  (`--latency <ms>`, `--push <ms>`, `--realtime`, `--language`, `--units`), prints what
  each push commits and the end of each utterance, and reports push compute time
  (median, p95, max), RTF, text delay (at each push that adds text, the audio pushed minus
  the end of the last segment) and commit delay, in audio time.

### Distributing an app

Packages need macOS 15 and nothing in the bundle: Core ML is part of the OS, and the
binary links only system frameworks. The first load of a package on a machine compiles each
Neural Engine model (10–30 s for Parakeet or Whisper large-v3); load models in the
background with a progress indicator
([REC-L-0004](../../../docs/lessons/REC-L-0004-ane-compile-cache.md)).

Models are data, not code, so they don't have to ship in the bundle. Published packages are
Hugging Face repositories pinned in the catalog (`yorganci/transcribe-catalog`,
[catalog.md](../../../docs/spec/catalog.md)); download them into e.g.
`~/Library/Application Support/<app>/models/`, check them with `Package::verify()`, and
load them with `AnyModel::load` ([model-package.md](../../../docs/spec/model-package.md#distribution)).
Every package carries its weights' `LICENSE` and `NOTICE`, which an app redistributing
them passes on.

### Tests

`cargo test` runs the Whisper, Parakeet, Nemotron and Cohere tests on the exported packages
in `models/` selected by `TRANSCRIBE_TEST_MODELS` (comma-separated names or globs, default
`whisper-tiny.en,parakeet-tdt-0.6b-v3,nemotron-3.5-asr-0.6b,parakeet-realtime-eou-120m`;
`cohere-*` for Cohere; `*` for all) and skips them when
none are exported ([REC-0005](../../../docs/decisions/REC-0005-test-budget.md)). Each
package's `reference.json` must be reproduced token for token.
