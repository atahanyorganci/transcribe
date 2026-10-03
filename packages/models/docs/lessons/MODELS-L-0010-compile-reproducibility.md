---
id: MODELS-L-0010
status: graduated
graduated-to: "packages/models/tests/test_package.py::test_exports_are_reproducible"
provenance:
  - issue #29, branch fix/deterministic-palettes, 2026-10-03
  - MODELS-L-0009 (the `coremldata.bin` difference it set aside)
---

# Compiling the same Core ML model twice gives different bytes: the compiler writes user-defined metadata in random order and records a hash of the spec, whose serialization varies between processes

## What happened

With the palettes made deterministic
([MODELS-L-0009](MODELS-L-0009-kmeans-reproducibility.md)), two exports of
`whisper-tiny.en` still differed in two kinds of files, and so in their manifests:

- `coremldata.bin` of the single-function decoder. Compiling one `.mlpackage` twice with
  `ct.models.utils.compile_model`, in one process, gave two different files.
- `analytics/coremldata.bin` of the multifunction encoder and front end, between exports
  in two processes. `model.mil`, the weights and the top-level `coremldata.bin` were
  identical.

## Why

- `ct.convert` records user-defined metadata (`com.github.apple.coremltools.version`,
  `.source`, `.conversion_date`, sometimes `.source_dialect`). Core ML's compiler copies
  it into `coremldata.bin`, with the entries in an order that changes from compile to
  compile, and the date changes daily. `save_multifunction` drops the metadata, which is
  why only single-function models (the decoders) showed it.
- `analytics/coremldata.bin` holds `modelHash`, the base64 SHA-256 of the spec file
  (`Model.mlmodel`) in the `.mlpackage` (checked against `hashlib`). The spec of the same
  model serializes differently in different processes: the parsed messages compare equal,
  and `SerializeToString(deterministic=True)` (map entries sorted) gives equal bytes, but
  coremltools' default serialization doesn't. Fixing `PYTHONHASHSEED` doesn't help. The
  cause is likely protobuf's map ordering in its native runtime; not confirmed.

## Rule

`package.write` compiles every model from a canonical spec (`package.canonicalize`): the
user-defined metadata cleared and the spec rewritten with `deterministic=True`. The
manifest records the coremltools version.

## Graduated

`test_exports_are_reproducible` writes a package with a palettized single-function model
(carrying coremltools' metadata) and a multifunction model in each of two Python
processes, and asserts the two manifests (every file's size and SHA-256) are equal and the
compiled single-function model has no coremltools metadata. Without `canonicalize`, or
with it rewriting only specs that had metadata, the test fails.
