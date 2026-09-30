# transcribe

A Rust workspace for transcription applications and shared libraries.

## Layout

- `packages/`: all application and shared library crates.

The workspace is intentionally empty; the previous implementation has been removed.

## Development

Run `nix develop` to enter the Rust development shell.

Create an application or shared library:

```sh
cargo new packages/transcribe-cli
cargo new --lib packages/transcription
```

Cargo adds new crates to the root workspace's `members`. Use the shared
`workspace.package` metadata and `workspace.dependencies` in member manifests
where appropriate.

Once there are workspace members:

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features
cargo deny check licenses
```

## License

Licensed under the [Apache License 2.0](LICENSE).
