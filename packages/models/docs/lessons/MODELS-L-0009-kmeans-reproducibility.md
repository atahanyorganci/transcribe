---
id: MODELS-L-0009
status: graduated
graduated-to: "packages/models/tests/test_package.py::test_palettes_are_exact_below_10000_values"
provenance:
  - branch feat/streaming (issue #5), 2026-10-02
  - issue #29, branch fix/deterministic-palettes (the fix and its test)
---

# 6-bit exports are not bit-reproducible: coremltools clusters tensors under 10,000 values with scikit-learn's threaded k-means

## What happened

Exporting `nemotron-3.5-asr-0.6b` twice from the same checkpoint and code gave encoder
weights that differ in 1 byte of 483 MB; another pair of exports differed in a comma of the
62 s clip's transcript ("nearer," against "nearer"). Every other file but Core ML's
`coremldata.bin` metadata was identical. Two int8 exports of `parakeet-realtime-eou-120m`
were byte-identical.

## Why

`package.KMeansPalettes` calls coremltools' `_get_kmeans_lookup_table_and_weight`, which
uses kmeans1d (exact, deterministic) only for float16 tensors of at least 10,000 values,
and scikit-learn's `KMeans` (`random_state=0`, but threaded Lloyd iterations) for the
others. Palettized tensors start at 2,048 values, so e.g. Nemotron's depthwise convolution
weights (1,024 × 9 = 9,216 values, 24 of them) take the scikit-learn path. Its centroids
vary from run to run by about 1e-17 (summation order across threads); cast to float16 they
almost always agree, but a centroid on a rounding boundary flips a bit. On a 9,216-value
tensor, 20 calls in one process gave 20 different float64 palettes and one float16
palette; kmeans1d gave one, with 10 % lower squared error (5.51e-6 against 6.08e-6).

The packages with such tensors (2026-10-03): Parakeet TDT v2 and v3 and Nemotron 3.5 ASR
(27 each: 24 depthwise convolutions `[1024, 1, 9]`, 3 subsampling convolutions
`[256, 1, 3, 3]`) and Cohere Transcribe (3 subsampling convolutions). Whisper's palettized
tensors all have 10,000 values or more.

The `coremldata.bin` difference has a cause of its own:
[MODELS-L-0010](MODELS-L-0010-compile-reproducibility.md).

## Rule

A package's `reference.json` belongs to that build of the package: re-exporting can change
marginal tokens, so references are always rewritten with the package (the exporter does).
Exports call `_get_kmeans_lookup_table_and_weight(..., force_kmeans1d=True)` for every
palettized tensor, which is deterministic and exact.

## Graduated

`package.KMeansPalettes` forces kmeans1d (vendored in coremltools as
`coremltools._deps.kmeans1d`; no new dependency).
`test_palettes_are_exact_below_10000_values` asserts that a `[1024, 9]` float16 tensor's
palette and indices equal kmeans1d's exact clustering of its distinct values, and
`test_exports_are_reproducible` that two exports in two processes are byte-identical.

Re-exported with kmeans1d (2026-10-03, Apple M4), `nemotron-3.5-asr-0.6b` twice gives
byte-identical packages. Against the previous builds, only the weights holding the tensors
above changed (Cohere: `encoder_0` alone), and accuracy didn't move beyond the sets' noise:
over 20 evaluations (LibriSpeech-20, the 62 s clip, FLEURS de/fr/es/ja, Nemotron's four
stream latencies) errors went from 317 to 315, no set by more than 6 (Nemotron FLEURS ja
CER 11.91 to 10.61 %; FLEURS es 8.20 to 9.38 %, one utterance spelling out "km").
