# `transcribe-cli` - The `transcribe` command

Speech to text on Apple silicon with the published model packages. `transcribe <file>`
transcribes a WAV file with an installed model; `transcribe pull` downloads models from the
catalog ([catalog.md](../../../docs/spec/catalog.md), REC-0025) and verifies them; settings
and cache follow the XDG Base Directory specification. Models run through
`transcribe-model-darwin` (Core ML); the binary is macOS only and says so elsewhere. Design:
[CLI-0003](decisions/CLI-0003-cli-design.md).

## Application

### Entry points

```
transcribe [GLOBAL OPTIONS] [OPTIONS] <INPUT>
transcribe [GLOBAL OPTIONS] <COMMAND> [ARGS]
```

| Command | What it does | Network |
|---|---|---|
| `transcribe <INPUT>` | Transcribes one WAV file at 16 kHz with an installed model; writes text, `srt`, `vtt` or `json` to stdout or `-o FILE`. | never |
| `models` (`ls`) | Every catalog model with its size, languages, streaming, license and status on this machine; `--installed`, `--json`. | fetches the catalog (falls back to the cached or built-in one, with a note) |
| `info <MODEL>` | A model's capabilities, every variant (the one this build uses marked), and its installed package's models; `--json`. | never |
| `pull [MODEL]...` | Installs or updates models, then compiles them for the Neural Engine; `--installed` (every update), `--all`, `--force`, `--no-warmup`. Never asks. | fetches the catalog and the packages |
| `rm <MODEL>...` (`remove`) | Removes installed packages after asking; `--all`. | never |
| `verify [MODEL]...` | Checks every installed file's size and SHA-256. | never |
| `config` | The configuration in effect: the config file, the cache, the catalog, and every setting with its source. | never |
| `completions <SHELL>` | A completion script (`bash`, `zsh`, `fish`, `elvish`, `powershell`). | never |

A file named like a command is given as `./models`.

### Options

Global (also after a command):

| Flag | Env | Meaning |
|---|---|---|
| `-c, --config <PATH>` | `TRANSCRIBE_CONFIG` | Config file (default `$XDG_CONFIG_HOME/transcribe/config.toml`); a missing default is fine, a missing given file is an error. |
| `--no-config` | | Ignore the config file. |
| `--cache-dir <DIR>` | `TRANSCRIBE_CACHE_DIR` | Cache root (default `$XDG_CACHE_HOME/transcribe`); models are in `<DIR>/models`. |
| `-y, --yes` | | Answer yes to the questions before destructive actions (`rm`, overwriting an output file). No config key or environment variable can. |
| `-q, --quiet` / `-v, --verbose` | | Only errors and warnings on stderr / timings and model details (`-vv`: paths, HTTP requests). |
| `--color <auto\|always\|never>` | `NO_COLOR` | Color of stderr's labels. |

Transcribing:

| Flag | Env | Config key | Default |
|---|---|---|---|
| `-m, --model <MODEL>` (a model id, or a package directory: a value with `/` or starting with `.` or `~`) | `TRANSCRIBE_MODEL` | `model` | `parakeet-tdt-0.6b-v3` |
| `-l, --language <CODE>` (`auto`: the model detects it; Cohere uses English; locales such as `de-DE` go to the model as they are) | | `language` | `auto` |
| `-t, --translate` (models with `translate`) | | | off |
| `-f, --format <text\|srt\|vtt\|json>` | | `format` | `text` |
| `-o, --output <FILE>` (an existing file is overwritten after confirmation) | | | stdout |
| `--no-timestamps` (Whisper in fixed 30 s windows; not with `srt` or `vtt`) | | `timestamps` | timestamps on |
| `--units <cpu\|gpu\|ane\|all>` (every model on these units) | | `compute_units` (`package`: each model's own) | each model's own |

### Configuration

- **Locations:** the config file `$XDG_CONFIG_HOME/transcribe/config.toml`, the cache
  `$XDG_CACHE_HOME/transcribe/`, on macOS too. An `XDG_*` variable that is unset, empty or
  relative is ignored and `~/.config` / `~/.cache` apply. Directories the CLI creates get mode
  0700.
- **File:** TOML with the keys `model`, `language`, `format`, `timestamps`, `compute_units`,
  `cache_dir` (`~` expanded, relative to the file's directory), every key optional. An
  unknown key is a warning; an invalid value is an error (exit 2) naming the file, key and
  allowed values.
- **Precedence:** flag > environment variable > config file > default; `transcribe config`
  prints each value's source.
- **Catalog location:** `TRANSCRIBE_CATALOG_URL` replaces the catalog repository's URL (a
  mirror, or tests).

### Storage

```
$XDG_CACHE_HOME/transcribe/
├── catalog.json, catalog.etag     the last fetched catalog and its ETag
└── models/
    ├── <repository name>/         an installed package, e.g. parakeet-tdt-0.6b-v3-6bit-coreml
    ├── .staging/                  downloads in progress (removed when they end or fail)
    └── .lock                      held while installing or removing
```

- A model is installed when its variant's directory has a manifest, and current when that
  manifest's SHA-256 is the catalog's; `transcribe` notes an available update (from the
  cached catalog) and uses the installed version.
- Core ML's compile cache, `~/Library/Caches/transcribe/com.apple.e5rt.e5bundlecache`, is
  named after the executable and managed by Core ML (REC-L-0004); the CLI doesn't touch it.
  `pull` warms each model up in this executable, so later runs load in a fraction of a second.

### Catalog and downloads

- `models` and `pull` fetch the catalog with the cached copy's ETag (304 when unchanged; 5 s
  timeout); offline, `models` lists the cached copy, then the one built into the binary
  (`transcribe --version` shows its release), with a note.
- This build uses variants of runtime `coreml` on `macos-aarch64` whose `requires` it
  supports (package format 3; each architecture's `coreml_version`); among several, the
  first (REC-0026, open). Others are `needs a newer transcribe` or `not available here`.
- `pull` downloads a variant's manifest from its `url` (checked against the catalog), then
  its files, four at a time, following the Hub's redirects; each file is checked (size,
  SHA-256) and a failed one is retried twice from its start (no resuming, CLI-0002). The
  package is renamed into place once complete; an update replaces the installed version only
  then. Ctrl-C deletes the staging directory. The free space needed (size plus 10 %) is
  checked against the volume's capacity for important usage, or its available capacity where
  that answers 0 ([CLI-L-0001](lessons/CLI-L-0001-important-capacity.md)); nothing blocks
  the install when neither is known.

### Input and output

- **Input:** one WAV file at 16 kHz, integer or float samples, any number of channels
  (averaged to mono) (CLI-0001, open). Another sample rate, another format or an empty file
  is an error with the `ffmpeg` command that converts it. No stdin.
- **Output:** `text` (the transcript and a newline); `srt` (numbered cues, `HH:MM:SS,mmm`);
  `vtt` (`WEBVTT`, `HH:MM:SS.mmm`); `json` (`input`, `model`, `language`, `duration`,
  `text`, `segments` with `start`, `end`, `text`, times in seconds). Cohere's cues are its
  ~35 s chunks (a warning says so).

### Questions, errors and exit codes

- Questions (`[y/N]`) are asked before `rm` and before overwriting an output file, on a
  terminal; `-y` answers yes; without a terminal the action fails with `help: pass -y`.
- Errors go to stderr as `error: …` with a `help: …` line where there is a fix (the closest
  model ids, `transcribe pull <model>` and its size, the model's languages, the `ffmpeg`
  command).
- `transcribe completions <shell>` reads no settings: a broken config file doesn't break
  shells that source it.
- Exit codes: `0`; `1` a runtime failure (transcription, a missing model, a download or
  verification, the catalog unreachable for `pull`, a declined question); `2` a usage or
  configuration error (including an unknown model id); `130` Ctrl-C.

### Dependencies

`transcribe-model-darwin` and `transcribe-core`; `clap` and `clap_complete`; `tokio`;
`reqwest` with the system's TLS (`native-tls`: `rustls` with `aws-lc-rs` isn't in
`deny.toml`'s licenses); `indicatif`; `toml`; `hound`; `sha2`; `objc2-foundation` (free
space).

### Packaging

`nix/pkgs/transcribe.nix` ([CLI-0004](decisions/CLI-0004-nix-package.md)): `packages.transcribe`
(and `default`, and `checks.transcribe`) on `aarch64-darwin`, built by nixpkgs'
`rustPlatform` from the workspace and `catalog.json`, its tests run in the build, with
completions for bash, zsh and fish (`share/bash-completion`, `share/zsh/site-functions`,
`share/fish/vendor_completions.d`). `--version` reports the flake's revision.

```sh
nix build .#transcribe            # result/bin/transcribe and the completions
nix run . -- models
nix profile install .#transcribe
```

### Tests

`cargo test -p transcribe-cli`: unit tests (the command line, XDG resolution, precedence and
config errors, the catalog's variant choice and suggestions, questions, WAV reading, output
formats, manifest paths, free space) and the binary against a local server that imitates
the Hub (catalog caching and 304, offline fallback, install, update, a corrupt download, a
variant needing a newer build, verify, `rm` with and without `-y`, `config`, the default
command without the network, and `models/whisper-tiny.en` end to end when exported).
`cargo test -p transcribe-cli -- --ignored` pulls `whisper-tiny.en` from Hugging Face.
