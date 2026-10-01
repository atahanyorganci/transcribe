---
id: REC-0005
status: proposed
provenance:
  - user decision, 2026-10-01: "20 samples are enough, no test should take longer than 10 minutes"
  - commit 315bb66 (TRANSCRIBE_TEST_MODELS)
  - commit b049b73 (librispeech-20, one-minute long clip, per-device references)
  - commit 4259170 (tests that need any model use the smallest one)
supersedes: []
superseded-by: []
---

# REC-0005: Every test, benchmark and evaluation run finishes within 10 minutes

## Question

With all Whisper sizes and precisions exported, a full pass took hours: a 200-utterance
evaluation of 24 packages ran for more than an hour, and one Rust test run over the large
packages took 7.5 minutes. How big may a single run be?

## Options

- **A. Full coverage per run:** 200 utterances (or all 2,620), every package on every
  device, a 4-minute long-form clip.
- **B. A 10-minute budget per run:** a 20-utterance evaluation set, a one-minute long-form
  clip, Rust tests on `whisper-tiny*` by default (`TRANSCRIBE_TEST_MODELS` selects others),
  the long clip on the GPU only, and one export per process.
- **C. Size runs by statistical power:** as many utterances as a WER difference of interest
  needs.

## Decision

B, decided by the user: 20 samples are enough, and no single run may take longer than
10 minutes on the development machine.

## Consequences

- One 20-utterance run can't resolve WER differences below about 1 pp (see the intervals
  below); decisions that rest on smaller differences need several runs or a larger set
  run deliberately, and must say so.
- Quantized packages have GPU graphs only, because their CPU references alone took
  ~6 minutes per large package ([REC-0006](REC-0006-quantization.md)).
- Tests that need any model use the smallest selected one: tests run concurrently, and
  three concurrent large-v3 loads swapped.
- New models or sets re-check these timings.

## Evidence

Run times on an Apple M4 (10-core GPU), 16 GB:

| Run | Before | After |
|---|---|---|
| Rust Whisper tests, the 8 large-v3/turbo packages | 7.5 min (three tests loaded large-v3 at once) | 1.5 min; 2.6 min with short-window cases |
| Rust workspace tests, default selection | — | 15–16 s |
| `bench`, 8 large packages, 2 clips, 2 runs | — | 3 min |
| Reference rewrite, large-v3-q8 with CPU graphs | 344 s | GPU only: under 1 min |
| Export, large-v3 fp32 (GPU) | — | 187–217 s |
| Export, large-v3 q8 | — | 94–120 s |
| `transcribe-eval`, 3 large-v3 packages × 2 encoder modes, 20 utterances | — | 2.4 min |
| `transcribe-eval`, 2 packages × 2 modes, long clip with timestamps | 4-minute clip | 62 s clip: 23 s |
| Quantization evaluation, 24 packages, 200 utterances | > 1 hour | — |
| Estimated full pass, all packages and devices | ~1 h 45 min (CPU graphs for quantized) | ~50 min (GPU only), every run < 10 min |

Resolution of one run (WER difference against fp32, 95 % bootstrap interval):

| Set | Package | Difference |
|---|---|---|
| 200 utterances | large-v3-turbo-q4 | +0.18 pp [−0.03, +0.40] |
| 20 utterances | large-v3-q4 | +0.22 pp [−0.52, +1.51] |
