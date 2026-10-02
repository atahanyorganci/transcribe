---
id: MODELS-L-0002
status: active
graduated-to: "packages/models/src/transcribe_models/coreml/package.py (Runner)"
provenance:
  - branch feat/coreml, commit 2828937 (Whisper on Core ML)
---

# coremltools lets Core ML release NumPy inputs after `predict` returns, which corrupts Python's heap: keep every input alive

## What happened

The Python twin of the Whisper large-v3 Core ML decoder crashed with segmentation faults
in NumPy (`np.exp`, `argmax`, `random.randn`, `libsystem_m`'s `log`) a few decoding steps
into a window. The traceback's Python line numbers didn't match the code; macOS crash
reports showed writes to address 0 in NumPy's allocator, and once
`_PyObject_Free` called from `libcoremlpython.so` inside an Objective-C object's C++
destructor. It reproduced deterministically with one prediction of the Whisper front end
(a 480,000-sample float32 input) followed by large NumPy allocations, and never when the
input array was still referenced by the script. Whisper tiny and the Parakeet twin ran
without crashing, by luck of allocation sizes; an earlier crash of an experimental
Parakeet decoder after the package's models had run fits the same cause. Memory pressure,
PyTorch in the same process, compute units (CPU, GPU, Neural Engine) and coremltools'
`write_state` were each ruled out.

## Why

coremltools 9.0 wraps NumPy inputs as `MLMultiArray`s without copying and releases its
reference from the Objective-C side when Core ML lets go of the array, which can be after
`predict` returns. If the caller no longer holds the array, that release frees it outside
Python's normal path and leaves the allocator inconsistent; later allocations crash
anywhere. (Inferred from the crash reports and the experiments above; not documented.)

## Rule

Every Core ML prediction from Python goes through `coreml.package.Runner.predict`, which
keeps a reference to every input dictionary for the model's lifetime (and copies the
outputs). Rust (`transcribe-coreml`) is unaffected: its multi-arrays are owned by
Objective-C reference counting.

## Why it is not a test yet

The crash depends on allocation sizes and timing; the reference generation of every Core
ML package (`transcribe-export references`) exercises the path, but no small test
reproduces it reliably.

---

_Renumbered from `MODEL-MLX-L-0002` when `transcribe-model-mlx` (`packages/model-mlx`) was renamed
`transcribe-models` (`packages/models`), 2026-10-01._
