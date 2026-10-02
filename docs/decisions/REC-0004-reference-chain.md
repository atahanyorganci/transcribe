---
id: REC-0004
status: superseded
provenance:
  - commit f294261 (first exporter verified against openai-whisper)
  - commit 8e10205 (Python twin of the Rust decoder; relative encoder tolerance)
  - commit d789313 (transcribe-eval)
  - commit b049b73 (per-device references)
  - PLAN-whisper-parity.md, status section (deleted in this branch; at commit 4c2e49b)
supersedes: []
superseded-by: [REC-0017]
---

# REC-0004: Verify exports against PyTorch, and hold the Rust decoder to the Python decoder's transcripts of the same graphs

## Question

The Rust runtime can't run PyTorch, yet both the exported graphs and the Rust decoding loop
must be right. What chain of checks establishes that, for every size and precision, and
which checks are exact?

## Options

- **A. Compare Rust output with PyTorch directly:** needs PyTorch and the checkpoints in the
  Rust test environment.
- **B. A chain of exact checks:** the exporter compares the exported graphs with PyTorch
  (log-mel, encoder output, language, greedy tokens without and with timestamps); a Python
  twin of the Rust decoder writes `reference.json` from the exported graphs; the Rust tests
  must reproduce it token for token.
- **C. Tolerances only:** accept outputs within a word error rate of the reference.

## Decision

B for float32, C for reduced precision:

- float32 exports must match PyTorch token for token; a difference is accepted only at a
  near-tie (the top two logits within 1e-3), and the encoder must match within 1e-3 of its
  largest value.
- float16, bfloat16 and quantized exports can't match exactly. The exporter only checks
  them for sanity (JFK within 10 % WER of PyTorch); their accuracy is measured with
  `transcribe-eval` ([MODELS-0001](../../packages/models/docs/decisions/MODELS-0001-eval-method.md)).
- `reference.json` holds the Python decoder's transcripts per device, made the way Rust runs
  the graphs (compiled on the GPU, uncompiled on the CPU), and Rust must reproduce them
  exactly at every precision.

## Consequences

- Every change to decoding rules is made in both decoders
  ([whisper-decoding.md](../../packages/model-darwin/docs/spec/whisper-decoding.md)).
- Graph changes regenerate the references (`transcribe-export references`).
- Rust tests need exported packages and skip without them; `TRANSCRIBE_TEST_MODELS` picks
  which ([REC-0005](REC-0005-test-budget.md)).
- Compiled and uncompiled graphs round differently, which is why references are per device
  ([REC-L-0002](../lessons/REC-L-0002-fused-rounding.md)).

## Evidence

**Exactness, float32, JFK clip** (correctness, so no machine class applies; run on an
Apple M4). All 10 checkpoints matched PyTorch token for token without and with timestamps,
with no near-ties. Encoder relative error (max difference ÷ largest value):

| Checkpoint | Encoder max diff / max |
|---|---|
| tiny.en | 4.9e-6 |
| tiny | 6.8e-5 |
| base.en | 1.1e-5 |
| base | 1.1e-4 |
| small.en | 5.9e-5 |
| small | 1.2e-4 |
| medium | 1.1e-4 |
| large-v3-turbo | 5.5e-4 |
| large-v3 | 3.6e-4 |

(medium.en passed; its value was not recorded.) The previous absolute bound (5e-2) would
not have scaled to larger models.

**The packages decode like openai-whisper:** LibriSpeech test-clean, 200 seeded utterances,
greedy, float32, same 30 s windows:

| Model | WER, our package | WER, openai-whisper |
|---|---|---|
| tiny | 7.75 % | 7.75 % |
| base | 4.45 % | 4.45 % |
| small | 3.58 % | 3.58 % |

**Why references are per device:** with references from uncompiled graphs, `whisper-base-q4`
on the GPU (compiled) omitted one comma (token 11) in segment 2 of the long clip. Every
float32, float16 and 8-bit case and every CPU case matched. With references from compiled
GPU graphs, all cases match.
