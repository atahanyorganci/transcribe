---
id: MODELS-0001
status: proposed
provenance:
  - commit d789313 (transcribe-eval)
  - commit 495a5ad (transcribe-eval --timestamps)
  - PLAN-whisper-parity.md, phase B (deleted in this branch; at commit 4c2e49b)
supersedes: []
superseded-by: []
---

# MODELS-0001: Judge packages by WER against openai-whisper run greedily on the same audio, with a bootstrap interval

## Question

Reduced-precision packages and long-form decoding can't match the reference token for token
([REC-0004](../../../../docs/decisions/REC-0004-reference-chain.md)). What measures their
accuracy, and against what?

## Options

- **Published WERs** from the Whisper paper: produced with beam search and temperature
  fallback, so a greedy decoder can't be compared with them.
- **openai-whisper run by us** on the same utterances: greedy and float32, in the same fixed
  30 s windows (`whisper.decode`), or `whisper.transcribe` with temperature 0 for long-form.
- **Text normalization:** none, a home-made one, or openai-whisper's normalizers.
- **Significance:** report the difference only, or with a confidence interval.

## Decision

- WER from `jiwer` on text normalized with openai-whisper's `EnglishTextNormalizer`
  (English) or `BasicTextNormalizer`.
- References are openai-whisper runs on the same audio and windows (`--reference`), and
  packages are compared with each other (`--baseline`).
- Differences come with a 95 % bootstrap interval over utterances (1,000 resamples).
- Every run writes per-utterance reports, so runs can be compared later.

Specified in [evaluation.md](../spec/evaluation.md).

## Consequences

- openai-whisper (and PyTorch) is a dependency of the `eval` extra.
- Published WERs are a sanity check only.
- The interval shows when a set is too small to support a claim
  ([REC-0005](../../../../docs/decisions/REC-0005-test-budget.md)).

## Evidence

The method reproduces openai-whisper: LibriSpeech test-clean, 200 seeded utterances,
float32, greedy, same windows:

| Model | WER, our package | WER, openai-whisper | Errors (sub / del / ins) |
|---|---|---|---|
| tiny | 7.75 % | 7.75 % | 213 / 37 / 46, identical |
| base | 4.45 % | 4.45 % | 132 / 17 / 21, identical |
| small | 3.58 % | 3.58 % | 91 / 36 / 10, identical |

Long-form, 4-minute clip, `whisper.transcribe` with temperature 0: tiny.en 2.37 % against
2.37 %, tiny 5.84 % against 5.68 % ([REC-0007](../../../../docs/decisions/REC-0007-timestamp-sampler.md)).

---

_Renumbered from `MODEL-MLX-0001` when `transcribe-model-mlx` (`packages/model-mlx`) was renamed
`transcribe-models` (`packages/models`), 2026-10-01._
