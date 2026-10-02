# transcribe

Speech-to-text for Rust applications. Models: OpenAI Whisper (`tiny` … `large-v3`) and
NVIDIA Parakeet TDT 0.6B v2/v3, on Apple silicon through MLX (GPU) or Core ML (Neural
Engine). Models are developed and exported in Python, then run natively from Rust behind a
platform-independent trait.

## Layout

| Package                                          | Name                             | Purpose                                                                                             | Spec                                       |
| ------------------------------------------------ | -------------------------------- | --------------------------------------------------------------------------------------------------- | ------------------------------------------ |
| [`packages/core`](packages/core)                 | `transcribe-core` (Rust)         | The task: `Transcriber` trait, `Audio`, `TranscribeOptions`, `Transcript`                           | [SPEC](packages/core/docs/SPEC.md)         |
| [`packages/mlx`](packages/mlx)                   | `transcribe-mlx` (Rust)          | Safe Rust bindings to MLX (via the vendored C API, mlx-c) and the MLX thread runtime                | [SPEC](packages/mlx/docs/SPEC.md)          |
| [`packages/coreml`](packages/coreml)             | `transcribe-coreml` (Rust)       | Safe Rust bindings to Core ML (over `objc2-core-ml`): models, multi-arrays, states                  | [SPEC](packages/coreml/docs/SPEC.md)       |
| [`packages/model-darwin`](packages/model-darwin) | `transcribe-model-darwin` (Rust) | `Transcriber` implementations for Apple silicon (Whisper, Parakeet) on MLX or Core ML; loads model packages | [SPEC](packages/model-darwin/docs/SPEC.md) |
| [`packages/model-mlx`](packages/model-mlx)       | `transcribe-model-mlx` (Python)  | MLX model implementations, Core ML conversion, exporters (`transcribe-export`) and evaluation (`transcribe-eval`) | [SPEC](packages/model-mlx/docs/SPEC.md)    |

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
  [Parakeet packages](docs/spec/parakeet-package.md).
- **Decisions:** choices with their options, consequences and the numbers behind them, in
  [`docs/decisions/`](docs/decisions) (`REC-`) and `packages/<name>/docs/decisions/`. Start
  with [REC-0001](docs/decisions/REC-0001-mlx-route.md) (why MLX) and
  [REC-0002](docs/decisions/REC-0002-model-package.md) (how models are distributed).
- **Lessons:** surprises that cost time, and the test or spec line that now guards against
  them, in [`docs/lessons/`](docs/lessons) (`REC-L-`) and `packages/<name>/docs/lessons/`.
- **Work in progress:** GitHub issues for work items; `WORKLOG.md` (not committed) for the
  state of the current task branch.

## Development

`nix develop` provides the Rust toolchain, `uv`, and a prebuilt MLX 0.32.3 (the `mlx-metal`
wheel, `nix/mlx.nix`) as `$MLX_DIR`, which `transcribe-mlx` compiles mlx-c against. The
Python side pins the same MLX (`packages/model-mlx/pyproject.toml`).

```sh
# Export model packages (checkpoints -> weights + MLX graphs) into models/, verified against
# the reference implementation (openai-whisper, NVIDIA NeMo) token for token.
uv sync
uv run transcribe-export whisper tiny.en tiny   # also: base small medium large-v3-turbo large-v3
uv run transcribe-export whisper large-v3-turbo --bits 8   # -> whisper-large-v3-turbo-q8 (also --dtype float16, --bits 4)
uv run transcribe-export parakeet tdt-0.6b-v2 tdt-0.6b-v3 --bits 8   # -> parakeet-tdt-0.6b-v3-q8 (GPU only)
uv run transcribe-export parakeet tdt-0.6b-v3 --coreml   # -> parakeet-tdt-0.6b-v3-coreml (Neural Engine, 6-bit weights)
uv run transcribe-export whisper large-v3 --coreml --compression int8   # -> whisper-large-v3-coreml-int8 (also fp16; default 6-bit)

# Word error rate on LibriSpeech (downloaded to testdata/), optionally against the reference.
uv run transcribe-eval models/whisper-small models/whisper-small-q8 --baseline whisper-small [--reference]
uv run transcribe-eval models/parakeet-tdt-0.6b-v3-q8 --reference --baseline nemo/parakeet-tdt-0.6b-v3
uv run transcribe-eval models/whisper-large-v3-coreml --set fleurs-de --language de
uv run transcribe-power models/parakeet-tdt-0.6b-v3-coreml models/parakeet-tdt-0.6b-v3-q8   # joules per transcription (sudo powermetrics)

cargo test --workspace                          # tests whisper-tiny*, parakeet-tdt-0.6b-v2-q8, parakeet-tdt-0.6b-v3-coreml; TRANSCRIBE_TEST_MODELS='*' for all
cargo run --release -p transcribe-model-darwin --example transcribe -- \
  models/parakeet-tdt-0.6b-v3-q8 testdata/jfk.wav  # any package
cargo run --release -p transcribe-model-darwin --example bench -- models/parakeet-* models/whisper-*

uv run pytest
nix fmt                                         # alejandra, deadnix, ruff (format + check), …
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo deny check licenses
```

An export (`models/whisper-<name>/`) is a [model package](docs/spec/model-package.md):
`manifest.json`, `config.json`, `vocab.tiktoken`, `weights.safetensors`, and per MLX version
and device the `encoder`, `decoder` and `sampler` graphs; a Core ML package (`--coreml`)
has compiled Core ML models instead of weights and graphs. The exporter also writes
`reference.json`, the transcripts the Rust tests must reproduce; it is not part of the
package.

## Using it

```rust
use transcribe_core::{Audio, TranscribeOptions, Transcriber};
use transcribe_model_darwin::{AnyModel, LoadOptions};

// Any package; or Whisper::load / Parakeet::load with their own options.
let mut model = AnyModel::load("models/parakeet-tdt-0.6b-v3-q8", LoadOptions::default())?;
let transcript = model.transcribe(Audio::new(&samples_16k_mono, 16_000), &TranscribeOptions::default())?;
println!("{}", transcript.text);
```

Segments carry the model's timestamps (`TranscribeOptions::timestamps`, on by default). For
the options, memory settings, threading and how to ship an app with MLX and downloaded
models, see the [`transcribe-model-darwin` spec](packages/model-darwin/docs/SPEC.md) and the
[`transcribe-mlx` spec](packages/mlx/docs/SPEC.md).

Model weights have their own licenses: Whisper MIT, Parakeet TDT CC-BY-4.0 (attribution:
"NVIDIA Parakeet TDT 0.6B v2/v3"). A package's manifest records its license.

## License

Licensed under the [Apache License 2.0](LICENSE). `packages/mlx/vendor/mlx-c` is MIT
licensed (see its `LICENSE`).
