---
id: REC-0003
status: proposed
provenance:
    - commit 17fec82 (refactor: move the exporters into the transcribe-model-mlx uv package)
supersedes: []
superseded-by: []
---

# REC-0003: Keep the Python side in a uv workspace package and share exported models and test audio at the repository root

## Question

The exporter was a standalone uv project inside the Rust crate
(`packages/model-darwin/export/`), writing `models/` and `testdata/` into that crate. It is
growing into model implementations for several architectures, an evaluation harness and a
profiler, and later runtimes (a Core ML crate, a CLI) will read the same models. Where does
the Python code live, and where do exported models and test audio go?

## Options

- **A. Status quo:** a uv project inside `packages/model-darwin/export/`, outputs inside
  `packages/model-darwin/`.
- **B. uv workspace, outputs in the Rust crate:** a root `pyproject.toml` with one member,
  `packages/model-mlx`; the exporter writes `packages/model-darwin/models/` and
  `testdata/`. Smallest diff; the Python package hard-codes a Rust crate's folder.
- **C. uv workspace, outputs at the root:** the same workspace; `models/` and `testdata/` at
  the repository root, gitignored, used by both sides.

## Decision

C. Neither package reaches into the other's folder, every future consumer finds models in
the same place, and commands run from the root have short paths
(`models/whisper-tiny.en`, `testdata/jfk.wav`).

## Consequences

- The Rust tests and examples resolve `models/` and `testdata/` from
  `CARGO_MANIFEST_DIR/../..`; the Python side finds the root as the directory whose
  `pyproject.toml` declares the uv workspace (`paths.repo_root`).
- One `uv.lock` and one `.venv` at the root; Ruff and pytest are configured there and Ruff
  runs in `nix fmt`.
- New architectures add `models/<arch>.py`, `export/<arch>.py` and `decode/<arch>.py` to
  `transcribe-model-mlx`.

## Evidence

No measurements: a layout decision. The layouts compared:

```
A                                   C (chosen)
packages/model-darwin/              pyproject.toml  uv.lock  .venv/
  export/{pyproject.toml,*.py}      models/  testdata/          (gitignored)
  models/  testdata/                packages/model-mlx/          (Python, writes ../../models)
                                    packages/model-darwin/       (Rust, reads ../../models)
```
