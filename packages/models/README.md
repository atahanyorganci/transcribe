# transcribe-models

The Python side of `transcribe`. Speech models are ported to PyTorch, converted to Core ML
and written as model packages ([docs/spec/model-package.md](../../docs/spec/model-package.md)),
which `transcribe-model-darwin` runs from Rust. The package's contract is in
[docs/SPEC.md](docs/SPEC.md).

```
src/transcribe_models/
├── whisper.py, parakeet.py,  PyTorch ports, Core ML conversion, export, Python twins
│   nemotron.py, cohere.py
├── decode/                   decoding on the host (windows, sampler, chunks, TDT and RNN-T loops)
├── licenses/                 license texts every package ships (MIT, CC BY 4.0, OpenMDW-1.1, NVIDIA, Apache-2.0)
├── reference/                openai-whisper and NeMo, checkpoints, test audio
├── package.py                package format: writer, loader, weight compression
├── eval/                     `transcribe-eval`: datasets, word error rate
├── power.py                  `transcribe-power`: energy per transcription
├── publish.py                `transcribe-publish`: Hugging Face repositories, model cards, catalog
├── paths.py                  repository paths (models/, testdata/)
└── cli.py                    `transcribe-export`
```

From the repository root:

```sh
uv sync                                         # .venv with all extras and dev tools
uv run transcribe-export whisper tiny.en        # -> models/whisper-tiny.en
uv run transcribe-export parakeet tdt-0.6b-v3   # -> models/parakeet-tdt-0.6b-v3
uv run transcribe-export nemotron 3.5-asr-0.6b  # -> models/nemotron-3.5-asr-0.6b
uv run transcribe-export nemotron realtime-eou-120m  # -> models/parakeet-realtime-eou-120m
uv run transcribe-export cohere transcribe-03-2026     # -> models/cohere-transcribe-03-2026
uv run transcribe-publish upload models/whisper-tiny.en --dry-run
uv run pytest
```

Each export checks the package against the reference implementation before writing
`reference.json`, the transcripts the Rust tests must reproduce.
