# transcribe

Speech-to-text for Rust applications. Models: OpenAI Whisper (`tiny.en` … `large-v3-turbo`,
`large-v3`), NVIDIA Parakeet TDT 0.6B v2/v3, NVIDIA Nemotron 3.5 ASR (offline and streaming),
NVIDIA Parakeet realtime EOU (streaming, end-of-utterance detection) and Cohere Transcribe, on
Apple silicon through Core ML (mostly on the Neural Engine). Models are ported and exported in Python, then run natively from Rust
behind a platform-independent trait.

## Layout

| Package                                          | Name                             | Purpose                                                                                       | Spec                                       |
| ------------------------------------------------ | -------------------------------- | --------------------------------------------------------------------------------------------- | ------------------------------------------ |
| [`packages/cli`](packages/cli)                   | `transcribe-cli` (Rust)          | The `transcribe` command: transcribes WAV files with installed models; installs, updates and verifies models from the catalog | [SPEC](packages/cli/docs/SPEC.md)          |
| [`packages/core`](packages/core)                 | `transcribe-core` (Rust)         | The task: `Transcriber` and `StreamingTranscriber` traits, `Audio`, `TranscribeOptions`, `Transcript`, the re-transcription stream | [SPEC](packages/core/docs/SPEC.md)         |
| [`packages/coreml`](packages/coreml)             | `transcribe-coreml` (Rust)       | Safe Rust bindings to Core ML (over `objc2-core-ml`): models, multi-arrays, states             | [SPEC](packages/coreml/docs/SPEC.md)       |
| [`packages/model-darwin`](packages/model-darwin) | `transcribe-model-darwin` (Rust) | `Transcriber` implementations for Apple silicon (Whisper, Parakeet, Nemotron, Cohere); loads model packages | [SPEC](packages/model-darwin/docs/SPEC.md) |
| [`packages/models`](packages/models)             | `transcribe-models` (Python)     | PyTorch ports, Core ML export (`transcribe-export`), evaluation (`transcribe-eval`, `transcribe-power`), publishing (`transcribe-publish`) | [SPEC](packages/models/docs/SPEC.md)       |

The repository is a Cargo workspace and a uv workspace (`pyproject.toml`, one `.venv` at the
root). Exported packages go to `models/` and test audio to `testdata/` at the root; both are
gitignored and shared by the exporters and the Rust tests.

## Documentation

Documentation follows the skills in [`.agents/skills`](.agents/skills):

- **Specs:** what each package promises its users, in `packages/<name>/docs/SPEC.md`, with
  implementation details in `packages/<name>/docs/spec/`. Contracts two packages implement
  together are in [`docs/spec/`](docs/spec): the
  [model package format](docs/spec/model-package.md),
  [Whisper packages](docs/spec/whisper-package.md) and
  [Parakeet packages](docs/spec/parakeet-package.md),
  [Nemotron packages](docs/spec/nemotron-package.md) and
  [Cohere packages](docs/spec/cohere-package.md), and the [catalog](docs/spec/catalog.md)
  of published packages.
- **Decisions:** choices with their options, consequences and the numbers behind them, in
  [`docs/decisions/`](docs/decisions) (`REC-`) and `packages/<name>/docs/decisions/`. Start
  with [REC-0017](docs/decisions/REC-0017-coreml-only.md) (Core ML on the Neural Engine, the only runtime)
  and [REC-0018](docs/decisions/REC-0018-package-format-3.md) (the package format) and
  [REC-0022](docs/decisions/REC-0022-hugging-face.md) (publishing on Hugging Face).
- **Lessons:** surprises that cost time, and the test or spec line that now guards against
  them, in [`docs/lessons/`](docs/lessons) (`REC-L-`) and `packages/<name>/docs/lessons/`.
- **Work in progress:** GitHub issues for work items; `WORKLOG.md` (not committed) for the
  state of the current task branch.

## Development

`nix develop` provides the Rust toolchain, `cargo-deny` and `uv`. Core ML is part of macOS
(15 or later); nothing else is needed.

```sh
# Export model packages (checkpoints -> Core ML models) into models/, checked against the
# reference implementation (openai-whisper, NVIDIA NeMo).
uv sync
uv run transcribe-export whisper tiny.en large-v3   # also: base(.en) small(.en) medium(.en) large-v3-turbo
uv run transcribe-export parakeet tdt-0.6b-v2 tdt-0.6b-v3   # -> parakeet-tdt-0.6b-v3 (6-bit weights)
uv run transcribe-export nemotron 3.5-asr-0.6b   # -> nemotron-3.5-asr-0.6b (40 locales, language detection, streams)
uv run transcribe-export nemotron realtime-eou-120m   # -> parakeet-realtime-eou-120m (English, end of utterance, streams)
uv run transcribe-export cohere transcribe-03-2026   # -> cohere-transcribe-03-2026 (needs `hf auth login` and accepted terms)
uv run transcribe-export whisper large-v3 --compression int8   # -> whisper-large-v3-int8 (also fp16; untested)

# Word error rate on LibriSpeech or FLEURS (downloaded to testdata/), optionally against the reference.
uv run transcribe-eval models/whisper-small --reference --baseline openai/small
uv run transcribe-eval models/parakeet-tdt-0.6b-v3 --reference --baseline nemo/parakeet-tdt-0.6b-v3
uv run transcribe-eval models/whisper-large-v3 --set fleurs-de --language de
uv run transcribe-eval models/nemotron-3.5-asr-0.6b --set fleurs-ja --language auto --reference   # CER for ja
uv run transcribe-eval models/nemotron-3.5-asr-0.6b --latency 0.32 --reference   # streamed in 320 ms chunks
uv run transcribe-eval models/cohere-transcribe-03-2026 --reference --baseline transformers/cohere-transcribe-03-2026
uv run transcribe-power models/parakeet-tdt-0.6b-v3   # joules per transcription (sudo powermetrics)
uv run transcribe-trace models/parakeet-tdt-0.6b-v3   # Neural Engine time per program, CPU hotspots (Instruments)

# Publish packages exported at a clean commit on Hugging Face (yorganci/<model>-<6bit|int8>-coreml),
# release them in the catalog (yorganci/transcribe-catalog; snapshot: catalog.json), then
# download them as an app would.
uv run transcribe-publish upload models/whisper-large-v3 --dry-run   # checks, writes the card
uv run transcribe-publish upload models/*        # --private: upload only, release later
uv run transcribe-publish release models/*       # packages already uploaded
uv run transcribe-publish check [whisper-large-v3] [--remote]

cargo test --workspace                          # tests whisper-tiny.en, parakeet-tdt-0.6b-v3, nemotron-3.5-asr-0.6b,
                                                # parakeet-realtime-eou-120m; TRANSCRIBE_TEST_MODELS='*' for all;
                                                # the CLI against a local Hub (-- --ignored: from Hugging Face)
cargo run --release -p transcribe-cli -- testdata/jfk.wav -m models/parakeet-tdt-0.6b-v3   # any package
uv run transcribe-eval models/parakeet-tdt-0.6b-v3 --set dictation   # also writes testdata/dictation/*.wav
cargo run --release -p transcribe-model-darwin --example bench -- --idle 1 models/parakeet-* models/whisper-*
cargo run --release -p transcribe-model-darwin --example plan -- models/parakeet-tdt-0.6b-v3   # ops per compute unit
cargo run --release -p transcribe-model-darwin --example stream -- \
  models/nemotron-3.5-asr-0.6b testdata/jfk.wav --latency 320   # as if live; any package

uv run pytest
nix fmt                                         # alejandra, deadnix, ruff (format + check), …
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo deny check licenses
```

An export (`models/whisper-<name>/`) is a [model package](docs/spec/model-package.md):
`manifest.json`, `config.json`, `vocab.tiktoken`, the compiled Core ML models
(`coreml/*.mlmodelc`) with their weights, and the weights' `LICENSE` and `NOTICE`. The exporter also writes `reference.json`, the
transcripts the Rust tests must reproduce; it is not part of the package.

## Using it

From the command line (`packages/cli`, macOS on Apple silicon):

```sh
nix profile install .#transcribe                # or: cargo install --path packages/cli
transcribe pull parakeet-tdt-0.6b-v3            # download, verify, compile for the Neural Engine
transcribe meeting.wav                          # 16 kHz WAV; text on stdout
transcribe interview.wav -m whisper-large-v3-turbo -l de -f srt -o interview.srt
transcribe models                               # the catalog, what is installed, updates
transcribe pull --installed                     # update every installed model
```

Settings live in `$XDG_CONFIG_HOME/transcribe/config.toml` (`transcribe config` shows them
with their sources) and models in `$XDG_CACHE_HOME/transcribe/models`. The Nix package
(`nix/pkgs/transcribe.nix`) installs completions for bash, zsh and fish;
`transcribe completions <shell>` prints them otherwise.

From Rust:

```rust
use transcribe_core::{Audio, TranscribeOptions, Transcriber};
use transcribe_model_darwin::{AnyModel, LoadOptions};

// Any package; or Whisper::load / Parakeet::load / Nemotron::load / Cohere::load with their own options.
let mut model = AnyModel::load("models/parakeet-tdt-0.6b-v3", LoadOptions::default())?;
let transcript = model.transcribe(Audio::new(&samples_16k_mono, 16_000), &TranscribeOptions::default())?;
println!("{}", transcript.text);
```

Segments carry the model's timestamps (`TranscribeOptions::timestamps`, on by default).
A dictation app calls `model.prepare(recorded_so_far)` when recording starts and every few
seconds after: the Neural Engine slows down within seconds of idling, and this wakes it for
the coming transcription ([REC-0027](docs/decisions/REC-0027-prepare.md)).

Audio that arrives as it is spoken streams ([REC-0012](docs/decisions/REC-0012-streaming-api.md)):
Nemotron and Parakeet realtime EOU natively, the other models by re-transcription.

```rust
use transcribe_core::{StreamOptions, StreamingTranscriber, TranscriptionStream};

let mut stream = model.stream(&StreamOptions::default())?;
for chunk in microphone {                   // 16 kHz mono, any length
    let update = stream.push(Audio::new(&chunk, 16_000))?;
    show(&update.committed, &update.tentative); // final segments, then the ones that may change
    if update.end_of_utterance { /* Parakeet realtime EOU: the speaker finished */ }
}
let transcript = stream.finish()?;
```

Published packages are on Hugging Face under [`yorganci`](https://huggingface.co/yorganci), one
repository per package, listed in the catalog
[`yorganci/transcribe-catalog`](https://huggingface.co/datasets/yorganci/transcribe-catalog)
([format](docs/spec/catalog.md); snapshot: [`catalog.json`](catalog.json)).
For the options, threading and how to ship an app with downloaded models, see the
[`transcribe-model-darwin` spec](packages/model-darwin/docs/SPEC.md).

Model weights have their own licenses: Whisper MIT, Parakeet TDT CC-BY-4.0 (attribution:
"NVIDIA Parakeet TDT 0.6B v2/v3"), Nemotron 3.5 ASR OpenMDW-1.1, Parakeet realtime EOU the
NVIDIA Open Model License, Cohere Transcribe Apache-2.0. A package's manifest records its
license, and every package ships the license text (`LICENSE`) and a `NOTICE` with the
attribution and the changes made to the weights.

## License

Licensed under the [Apache License 2.0](LICENSE).
