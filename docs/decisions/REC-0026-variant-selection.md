---
id: REC-0026
status: open
provenance:
  - REC-0025 (models with variants in catalog format 2)
  - user, 2026-10-03: defer choosing among variants; file it as open
supersedes: []
superseded-by: []
---

# REC-0026: How a reader chooses among a model's variants

## Question

In catalog format 2 ([catalog.md](../spec/catalog.md)) a model has one variant per runtime
and quantization. A reader first keeps the variants it can run (its runtime, the host's
platform, `requires` satisfied). When several remain (e.g. `onnx` in `int8` and `fp16` on a
CUDA machine, or Core ML `6bit` and `int8`), which one does it install and use, and can the
user choose?

## Options

- **A. The publisher's order:** the first remaining variant in the catalog's order; users
  can't choose.
- **B. A preference:** A, unless a quantization preference (a config key and a flag such as
  `--quantization int8`) selects another remaining variant.
- **C. A selector in the name:** `whisper-large-v3` takes A; `whisper-large-v3:onnx-int8`
  names a variant explicitly.
- **D. Ask:** a reader on a terminal lists the remaining variants and asks.

## Decision

Open. Until it is decided, readers take the first remaining variant (A); today every model
has one variant.

## Consequences

To be written with the decision: the CLI's flags or name syntax, the catalog's ordering
rule, and how installed variants of one model coexist.

## Evidence

Today: 14 models with one variant each (Core ML; `6bit`, or `int8` for Parakeet realtime EOU).
