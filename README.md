# transcribe

Speech-to-text for Rust applications. Models are developed and exported in Python, then
run natively from Rust behind a platform-independent trait.

## Layout

| Package | Crate | Purpose |
| --- | --- | --- |
| [`packages/core`](packages/core) | `transcribe-core` | The task: `Transcriber` trait, `Audio`, `TranscribeOptions`, `Transcript` |
| [`packages/mlx`](packages/mlx) | `transcribe-mlx` | Safe Rust bindings to MLX (via the vendored C API, mlx-c) and the MLX thread runtime |
| [`packages/model-darwin`](packages/model-darwin) | `transcribe-model-darwin` | `Transcriber` implementations for Apple silicon (Whisper) on `transcribe-mlx`; Python exporters in `export/` |

Why MLX exports: see [docs/benchmarks](docs/benchmarks/2026-10-01-whisper-export-routes.md).

## Development

`nix develop` provides the Rust toolchain, `uv`, and a prebuilt MLX 0.32.3 (the `mlx-metal`
wheel, `nix/mlx.nix`) as `$MLX_DIR`, which `transcribe-mlx` compiles mlx-c against.

```sh
# Export models (OpenAI checkpoints -> MLX graphs), verified against PyTorch token for token.
cd packages/model-darwin/export
uv run export_whisper.py tiny.en tiny          # also: base.en small large-v3-turbo ...
cd -

cargo test --workspace                          # model tests are skipped without exports
cargo run --release -p transcribe-model-darwin --example transcribe -- \
  packages/model-darwin/models/whisper-tiny.en packages/model-darwin/testdata/jfk.wav

cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo deny check licenses
```

An export (`models/whisper-<name>/`) holds `config.json`, `vocab.tiktoken`, per device
(`gpu/`, `cpu/`) an `encoder.mlxfn` (raw 16 kHz audio → cross-attention K/V, log-mel
included) and a `decoder.mlxfn` (one token with a preallocated KV cache), and
`reference.json` with the transcript the Rust tests must reproduce.

## Using it

```rust
use transcribe_core::{Audio, TranscribeOptions, Transcriber};
use transcribe_model_darwin::{Whisper, WhisperOptions};

let mut whisper = Whisper::load("models/whisper-tiny.en", WhisperOptions::default())?;
let transcript = whisper.transcribe(Audio::new(&samples_16k_mono, 16_000), &TranscribeOptions::default())?;
println!("{}", transcript.text);
```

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
  Resources/models/whisper-<name>/
```

Then remove Nix store references (`otool -L` must show only `/usr/lib`, `/System` and
`@rpath`), re-sign inside-out with your Developer ID and the hardened runtime, and notarize.
No compiler or Xcode is needed at run time: graphs are compiled (fused kernels) on the GPU
only, because MLX's CPU compilation invokes a C++ compiler.

## License

Licensed under the [Apache License 2.0](LICENSE). `packages/mlx/vendor/mlx-c` is MIT
licensed (see its `LICENSE`).
