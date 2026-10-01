# transcribe-model-mlx

The Python side of `transcribe`. Speech models are implemented in MLX and exported as
model packages ([docs/model-format.md](../../docs/model-format.md)), which
`transcribe-model-darwin` runs from Rust.

```
src/transcribe_model_mlx/
├── package.py         package format: writer and reader
├── paths.py           repository paths (models/, testdata/)
├── cli.py             `transcribe-export`
├── models/<arch>.py   MLX implementations (mlx + numpy only)
└── export/<arch>.py   checkpoint conversion, verification against the reference, export
```

From the repository root:

```sh
uv sync                                         # .venv with all extras and dev tools
uv run transcribe-export whisper tiny.en tiny   # -> models/whisper-tiny.en, models/whisper-tiny
uv run pytest
```

Each `export/<arch>.py` checks its export against the reference implementation before
writing `reference.json`, the transcript the Rust tests must reproduce.
