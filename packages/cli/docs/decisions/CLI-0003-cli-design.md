---
id: CLI-0003
status: proposed
provenance:
  - the user's review of the CLI plan, 2026-10-03 (four rounds; the plan file was removed)
  - branch feat/cli (packages/cli)
  - REC-0025 (the catalog repository), CLI-0001 (input formats), CLI-0002 (resuming downloads)
supersedes: []
superseded-by: []
---

# CLI-0003: `transcribe` transcribes one file with installed models; only `pull` downloads; settings and models follow XDG; tokio and reqwest with the system's TLS

## Question

The packages are published and listed in the catalog repository (REC-0025). Users need a
command to install models and transcribe audio. What are its commands, where do its
settings and models live, when does it touch the network, and what is it built on?

## Options

Considered with the user (2026-10-03):

- **Default command:** `transcribe <file>`, or an explicit `transcribe run <file>`.
- **Inputs:** several files per run, stdin, or one file.
- **Downloads:** `transcribe` downloads a missing model (asking first, `-y`, `--offline`),
  or only `pull` downloads.
- **Updates:** with new binaries only, from each repository's `main`, or from the catalog
  repository (REC-0025).
- **Locations:** macOS's `~/Library/Application Support` and `~/Library/Caches`, or the XDG
  directories; models as data (`$XDG_DATA_HOME`) or cache (`$XDG_CACHE_HOME`).
- **Questions:** before downloads and destructive actions, with a config key to silence them,
  or before destructive actions only, `-y` per command.
- **Config:** `config init/get/set/path`, or one `config` that shows everything; unknown keys
  an error or a warning.
- **Names:** aliases and prefixes, or exact ids.
- **Code:** a catalog library crate and the CLI, or one crate.
- **Async and HTTP:** blocking `ureq`, `NSURLSession`, or `tokio` and `reqwest`; `reqwest`'s
  `rustls` (with `aws-lc-rs`) or the system's TLS (`native-tls`).

## Decision

- `transcribe <INPUT>` transcribes one WAV file (16 kHz, CLI-0001) with an installed model
  and never uses the network; commands `models`, `info`, `pull`, `rm`, `verify`, `config`,
  `completions`.
- Only `pull` downloads, and never asks: `pull <model>` installs or updates, `pull
  --installed` updates every installed model, `--all`, `--force`, `--no-warmup`. A missing
  model is an error naming `transcribe pull <model>` and its size. `models` shows updates
  (the catalog repository, REC-0025); `transcribe` notes one from the cached catalog.
- Config in `$XDG_CONFIG_HOME/transcribe/config.toml`, cache and models in
  `$XDG_CACHE_HOME/transcribe`, on macOS too; directories created with mode 0700. Models are
  cache (re-downloadable and verifiable), in directories named after their repositories.
- Destructive actions (`rm`, overwriting an output file) ask on a terminal; `-y` answers, on
  the command line only; without a terminal they fail.
- `transcribe config` shows every setting with its source; unknown keys are warnings. Exact
  model ids; no aliases. Default model `parakeet-tdt-0.6b-v3`.
- One crate, `transcribe-cli`; `tokio` and `reqwest` with `native-tls` (macOS's Security
  framework), which keeps `deny.toml` unchanged.

Decided while implementing (proposed with this record):

- **`TRANSCRIBE_CATALOG_URL`** replaces the catalog URL, for mirrors and for the tests'
  local Hub.
- **An unknown model id is a usage error** (exit 2), with the closest ids; a model that isn't
  installed is a runtime error (exit 1).
- **`pull` warms up** (`LoadOptions { warmup: true }`, which runs every input length and so
  compiles every function) in the same executable as `transcribe`, whose loads then skip
  warm-up (`warmup: false`): the Neural Engine compile cache is per executable (REC-L-0004).
- **`pull` continues** after a model fails and exits 1 at the end; a model that needs a newer
  build is an error when named, a warning with `--installed` or `--all`.
- **Downloads:** four files at a time; a file is retried twice from its start; the manifest is
  checked against the catalog, the config's `coreml_version` against `requires.graph`, and
  the package with `Package::open` before it is renamed into place; free space is the
  volume's capacity for important usage (Foundation), which counts purgeable space.
- **`rm` and `verify`** also take the directory name of an installed package that is no longer
  in the catalog.
- **Language codes** are checked against the model's languages; locales (`de-DE`) pass
  through to the model.
- **Completions** are clap's static scripts: model ids aren't completed (dynamic completion
  needs clap_complete's unstable engine).
- **`--version`** prints the build's commit and the embedded catalog's release.
- **A load that takes over 3 s** changes the spinner to say the first load compiles for the
  Neural Engine.

## Consequences

- `examples/transcribe.rs` is gone; the README and `transcribe-model-darwin`'s spec point to
  the CLI.
- `transcribe-model-darwin`'s `Package` and `Manifest` parse and verify downloaded packages;
  the CLI is macOS only until another backend exists. A Linux build reads the same catalog
  and picks its runtime's variants (`catalog.rs`).
- The catalog's URL is a constant of the binary and its snapshot is embedded: a new catalog
  format needs a new binary (format 1 never shipped in a binary).
- Open: CLI-0001 (input formats), CLI-0002 (resuming downloads), REC-0026 (choosing among
  variants).

## Evidence

Apple M4, 2026-10-03, the release build:

| Step | Result |
|---|---|
| `transcribe models` (temporary XDG directories) | 14 models from the catalog repository; `catalog.json` and its ETag cached, directories 0700 |
| `transcribe pull whisper-tiny.en` | 29 MiB downloaded, verified and warmed up in 5.9 s |
| `transcribe pull parakeet-tdt-0.6b-v3` (the default model) | 475 MiB downloaded, verified and warmed up in 60 s |
| `transcribe testdata/jfk.wav` afterwards | 0.26 s in total (load 0.2 s, transcription 0.1 s: 198× real time) |
| Error paths | unknown id (exit 2, `did you mean whisper-large-v3`), not installed (exit 1, the `pull` command and size), `-l de` with an English model, `-t` without translation, `srt` with `--no-timestamps`, 44.1 kHz WAV (the `ffmpeg` command), `rm` and overwriting without a terminal (`pass -y`) |

Dependencies with `reqwest`'s `native-tls` pass `cargo deny check licenses` with the existing
`deny.toml` (MIT, Apache-2.0, Unicode-3.0, Zlib); `reqwest`'s default `rustls` with
`aws-lc-rs` fails it (ISC, BSD-3-Clause, CDLA-Permissive-2.0), checked in a scratch crate.

Tests: 18 unit tests and 8 integration tests against a local Hub (including
`models/whisper-tiny.en` end to end), and an ignored test that pulls from Hugging Face.
