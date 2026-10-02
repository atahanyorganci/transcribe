---
id: MODELS-L-0009
status: active
graduated-to: ""
provenance:
  - branch feat/streaming (issue #5), 2026-10-02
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

## Rule

A package's `reference.json` belongs to that build of the package: re-exporting can change
marginal tokens, so references are always rewritten with the package (the exporter does).
Exports should call `_get_kmeans_lookup_table_and_weight(..., force_kmeans1d=True)` for
every palettized tensor, which is deterministic and exact.

## Why it is not a test yet

Forcing kmeans1d changes every 6-bit package (the tensors of 2,048 to 9,999 values), so it
comes with a re-export and evaluation of all of them (issue to file with this lesson); then
a test exports a tiny model twice and compares the files.
