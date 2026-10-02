---
id: MODELS-L-0005
status: graduated
graduated-to: "packages/models/src/transcribe_models/reference/nemotron.py (nemo_hypothesis), reference/parakeet.py (nemo_hypothesis), eval/runner.py (run_nemo)"
provenance:
  - branch feat/nemotron (issue #25), 2026-10-02
---

# NeMo's `transcribe` leaves the encoder in training mode while the model reports eval mode: later `forward` calls run with dropout

## What happened

Checking the Nemotron port against NeMo, the 62 s clip's encoder output differed from
NeMo's by up to 2.8 (relative 0.93), while the tokens matched exactly and JFK's output
matched to 1.3e-5. The reference had been computed with `nemo.forward(...)` after a
`nemo.transcribe(...)` call on JFK. Calling `forward` three times in a row gave identical
outputs; calling `transcribe` in between changed them by a different amount on every run
(1.26, then 8.17). No attribute, buffer or parameter changed, and `nemo.training` stayed
`False`, but `encoder` and its submodules had `training == True` afterwards: dropout (0.1)
was on.

## Why

NeMo 3.0.0's transcription mixin restores the model's modes when `transcribe` ends, and
leaves the encoder (and the modules under it) in training mode; the top-level `training`
flag doesn't reflect its children. `transcribe` itself puts the model in eval mode on entry,
so its own outputs are right; only direct `forward` calls afterwards are random.

## Rule

Call `nemo.eval()` after every `nemo.transcribe(...)` before using the model's modules
directly. Check `[n for n, m in model.named_modules() if m.training]`, not `model.training`.

## Graduated

Every place that calls NeMo's `transcribe` restores eval mode right after it.
