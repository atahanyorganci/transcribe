# transcribe

Speech-to-text for Rust applications. Models are developed and exported in Python, then
run natively from Rust behind a platform-independent trait.

## Layout

| Package | Name | Purpose |
| --- | --- | --- |
| [`packages/core`](packages/core) | `transcribe-core` (Rust) | The task: `Transcriber` trait, `Audio`, `TranscribeOptions`, `Transcript` |
| [`packages/mlx`](packages/mlx) | `transcribe-mlx` (Rust) | Safe Rust bindings to MLX (via the vendored C API, mlx-c) and the MLX thread runtime |
| [`packages/model-darwin`](packages/model-darwin) | `transcribe-model-darwin` (Rust) | `Transcriber` implementations for Apple silicon (Whisper) on `transcribe-mlx`; loads model packages |
| [`packages/model-mlx`](packages/model-mlx) | `transcribe-model-mlx` (Python) | MLX model implementations and exporters (`transcribe-export`) that write model packages |

The repository is a Cargo workspace and a uv workspace (`pyproject.toml`, one `.venv` at the
root). Exported packages go to `models/` and test audio to `testdata/` at the root; both are
gitignored and shared by the exporters and the Rust tests.

Why MLX exports: see [docs/benchmarks](docs/benchmarks/2026-10-01-whisper-export-routes.md).
How models are packaged and distributed: [docs/model-format.md](docs/model-format.md).

## Development

`nix develop` provides the Rust toolchain, `uv`, and a prebuilt MLX 0.32.3 (the `mlx-metal`
wheel, `nix/mlx.nix`) as `$MLX_DIR`, which `transcribe-mlx` compiles mlx-c against. The
Python side pins the same MLX (`packages/model-mlx/pyproject.toml`).

```sh
# Export model packages (OpenAI checkpoints -> weights + MLX graphs) into models/, verified
# against PyTorch token for token.
uv sync
uv run transcribe-export whisper tiny.en tiny   # also: base small medium large-v3-turbo large-v3
uv run transcribe-export whisper large-v3-turbo --bits 8   # -> whisper-large-v3-turbo-q8 (also --dtype float16, --bits 4)

# Word error rate on LibriSpeech (downloaded to testdata/), optionally against openai-whisper.
uv run transcribe-eval models/whisper-small models/whisper-small-q8 --baseline whisper-small [--reference]

cargo test --workspace                          # tests whisper-tiny*; TRANSCRIBE_TEST_MODELS='*' for all
cargo run --release -p transcribe-model-darwin --example transcribe -- \
  models/whisper-tiny.en testdata/jfk.wav
cargo run --release -p transcribe-model-darwin --example bench -- models/whisper-*

uv run pytest
nix fmt                                         # alejandra, deadnix, ruff (format + check), …
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo deny check licenses
```

An export (`models/whisper-<name>/`) is a model package
([docs/model-format.md](docs/model-format.md)). It has:

- `manifest.json`: files, sizes and SHA-256;
- `config.json`;
- `vocab.tiktoken`;
- `weights.safetensors`;
- per MLX version and device, the graphs `graphs/mlx-0.32/{gpu,cpu}/{encoder,decoder}.mlxfn`.
  `encoder` takes raw 16 kHz audio and returns the cross-attention K/V (log-mel included);
  `decoder` decodes one token with a preallocated KV cache. Graphs take the weights as
  keyword arguments and hold no tensors.

The export also writes `reference.json`, the transcript the Rust tests must reproduce. It is
not part of the package.

## Using it

```rust
use transcribe_core::{Audio, TranscribeOptions, Transcriber};
use transcribe_model_darwin::{Whisper, WhisperOptions};

let mut whisper = Whisper::load("models/whisper-tiny.en", WhisperOptions::default())?;
let transcript = whisper.transcribe(Audio::new(&samples_16k_mono, 16_000), &TranscribeOptions::default())?;
println!("{}", transcript.text);
```

Segments carry the model's timestamps (`TranscribeOptions::timestamps`, on by default): Whisper
decodes long audio like `whisper.transcribe` (greedy), starting each window where the last
complete segment ended. `Whisper::stats` reports where the time of the last transcription
went.

Memory and speed on the GPU (`WhisperOptions`):
- **`short_windows` (default):** audio shorter than 30 s is encoded at 10 or 20 s instead
  of being padded to 30 s.
- **`cache_limit` (128 MiB by default, process-wide):** bounds the freed buffers MLX keeps
  for reuse. `Whisper::release_memory()` returns them.
- **Command buffers:** call `transcribe_mlx::runtime::limit_command_buffers(...)` at the
  start of `main`. MLX releases buffers only when their command buffer completes, and
  smaller command buffers lower the encoder's transient memory by ~300 MB at the same speed.

`Whisper` is `Send + Sync`; transcription takes `&mut self`. Apps depend on
`transcribe-core` for the API and pick the platform implementation at build time.

### Threading

MLX 0.32 binds streams to the thread that created them, and an exported graph refers to the
streams it was traced on (GPU `0`, CPU `1`). `transcribe-mlx` therefore runs all MLX work on
one process-wide thread that claims those streams at start (`transcribe_mlx::runtime`);
models are handles to state living there. Do not use MLX from other threads before it
starts.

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
No compiler or Xcode is needed at run time: graphs are compiled (fused kernels) on the GPU
only, because MLX's CPU compilation invokes a C++ compiler.

Models are data, not code, so they don't have to ship in the bundle. Download packages into
e.g. `~/Library/Application Support/<app>/models/`, check them with
`Package::verify(device)`, and load them with `Whisper::load`. Graphs only work with the MLX
minor version that exported them. When the app upgrades MLX, download the new graph set (a
few hundred KiB); the weights stay. See
[docs/model-format.md](docs/model-format.md#distribution).

## License

Licensed under the [Apache License 2.0](LICENSE). `packages/mlx/vendor/mlx-c` is MIT
licensed (see its `LICENSE`).
