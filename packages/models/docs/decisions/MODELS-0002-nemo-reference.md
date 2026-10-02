---
id: MODELS-0002
status: proposed
provenance:
  - commit 5b61081 (NVIDIA NeMo as the parakeet extra)
  - commit 9c46706 (transcribe-eval NeMo reference)
supersedes: []
superseded-by: []
---

# MODELS-0002: Verify Parakeet against NVIDIA NeMo, loaded in-process from the workspace

## Question

Parakeet exports must be verified against a reference implementation
([REC-0004](../../../../docs/decisions/REC-0004-reference-chain.md)), and the checkpoints
are `.nemo` archives. What is the reference, and where does it run?

## Options

- **NeMo in-process,** as a `parakeet` extra of `transcribe-models` (like openai-whisper
  for Whisper): it also loads the checkpoints.
- **NeMo in a separate environment,** writing reference fixtures that the exporter reads:
  keeps 236 dependencies out of the workspace, adds a second toolchain step.
- **parakeet-mlx** (`senstella/parakeet-mlx`, another MLX port): small, but a port checked
  against a port.
- **A PyTorch reimplementation:** one more implementation to trust.

## Decision

NeMo 3.0.0 in-process: `nemo_toolkit[asr]==3.0.0` in the `parakeet` extra. The exporter
loads the checkpoint with `ASRModel.restore_from` (float32, CPU, eval mode), converts its
state dict, and compares against `preprocessor`, `encoder`, `joint.project_encoder` and
`transcribe` (batch 1, default greedy decoding); `transcribe-eval --reference` runs the same
`transcribe`.

## Consequences

- The workspace lock grew by about 1,860 lines (Lightning, Hydra, numba, librosa, …);
  `uv sync` installs them.
- NeMo 3.0.0 declares Python 3.10 only; it runs on the workspace's 3.13. An upgrade of
  either is checked by re-running the exports' verification.
- Verification follows NeMo's batch-1 `transcribe`: its default decoding strategy
  (`greedy_batch`, label looping, `max_symbols` 10) is what the decoder mirrors.
- 2026-10-02: NeMo 3.0.0 is also the reference for Nemotron 3.5 ASR (saved by NeMo
  2.8.0rc0; [REC-0019](../../../../docs/decisions/REC-0019-nemotron-offline.md)). After
  `transcribe`, the model must be put back in eval mode
  ([MODELS-L-0005](../lessons/MODELS-L-0005-nemo-transcribe-train.md)).

## Evidence

On an Apple M4, 16 GB: installing `nemo_toolkit[asr]` into a fresh Python 3.13 environment
took 4 s from uv's cache (torch 2.14.1 already present); `ASRModel.restore_from` of the v2
checkpoint 4.9 s; NeMo's transcription of JFK on the CPU 0.7 s; on LibriSpeech-20 NeMo ran at
a real-time factor of 0.054 (v2) and 0.055 (v3), so a reference run fits the 10-minute budget
([REC-0005](../../../../docs/decisions/REC-0005-test-budget.md)).

---

_Renumbered from `MODEL-MLX-0002` when `transcribe-model-mlx` (`packages/model-mlx`) was renamed
`transcribe-models` (`packages/models`), 2026-10-01._
