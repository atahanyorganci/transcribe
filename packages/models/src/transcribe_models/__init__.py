"""Speech models for `transcribe`: PyTorch ports converted to Core ML and written as model
packages (`docs/spec/model-package.md`), checked against the reference implementations,
and evaluated by word error rate. The package's contract is `packages/models/docs/SPEC.md`.

- `whisper`, `parakeet`: the ports, their export, and the Python twins of the Rust decoders.
- `decode`: decoding on the host, independent of the runtime (shared by the twins).
- `reference`: openai-whisper and NVIDIA NeMo, checkpoints and test audio.
- `package`: the package format (writer, loader, weight compression).
- `eval`: evaluation sets, word error rate, runs; `power`: energy per transcription.
"""
