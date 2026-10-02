---
id: MODELS-L-0001
status: graduated
graduated-to: packages/models/tests/test_package.py (test_more_than_1024_weights)
provenance:
  - commit 7f8bc63 (fix(model-mlx): call graphs with an args tuple and a kwargs dict)
---

# MLX's Python bindings take at most 1024 keyword arguments per call

## What happened

Graphs take every weight as a keyword argument, and the exporter called them as
`imported(*args, **weights)`. Every size up to `medium` worked; the `large-v3` export failed
when verifying its own graphs with
`TypeError: nanobind::detail::nb_func_vectorcall(): too many (> 1024) keyword arguments`.
large-v3 had more than 1,024 weight tensors. Expected: no limit on keyword arguments, as for
plain Python functions.

## Why

MLX's Python bindings are built with nanobind, whose vectorcall path rejects calls with more
than 1024 keyword arguments. `mx.import_function` objects also accept the call form
`f(args_tuple, kwargs_dict)`, which passes the weights as one dictionary.

## Rule

Exported graphs are called and traced with `(args, kwargs)` as two arguments, never with
`**weights`.

## Graduated

`test_more_than_1024_weights` writes a package whose graph takes 1,100 weights, loads it and
checks the result; `package.write` (tracing) and `package.load_graphs` (calling) use the
two-argument form.

---

_Renumbered from `MODEL-MLX-L-0001` when `transcribe-model-mlx` (`packages/model-mlx`) was renamed
`transcribe-models` (`packages/models`), 2026-10-01._
