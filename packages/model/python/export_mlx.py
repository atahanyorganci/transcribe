"""Export the MLX Whisper graphs (`mlx_static.py`) as `.mlxfn` files for the Rust engine.

`mx.export_function` traces the function with example inputs; the weights, captured by
closure, are stored as constants in the file. Exports are made per device (`gpu`, `cpu`)
because the traced graph records the stream it runs on.

Writes `artifacts/mlx/<model>/<device>/{encoder,decoder_step}.mlxfn`.

Usage: uv run export_mlx.py [--model tiny.en] [--device gpu,cpu]
"""

from __future__ import annotations

import argparse
import time
from functools import partial

import mlx.core as mx
import numpy as np
from safetensors.numpy import load_file

import mlx_static as ms
from common import ARTIFACTS_DIR, fixtures_dir, write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="tiny.en")
    parser.add_argument("--device", default="gpu,cpu")
    args = parser.parse_args()

    fixture = load_file(str(fixtures_dir(args.model) / "jfk.safetensors"))
    report = {}
    for device in args.device.split(","):
        mx.set_default_device(mx.gpu if device == "gpu" else mx.cpu)
        params, dims = ms.load_params(args.model)
        positions = mx.arange(dims.n_text_ctx, dtype=mx.int32)
        encode = partial(ms.encoder, params, dims)
        step = partial(ms.decoder_step, params, dims, positions)

        mel = mx.array(fixture["mel"])
        cross_k, cross_v = encode(mel)
        cache = mx.zeros((dims.n_text_layer, 1, dims.n_text_ctx, dims.n_text_state))
        step_args = (
            mx.array([[0]], dtype=mx.int32),
            mx.array([0], dtype=mx.int32),
            cache,
            cache,
            cross_k,
            cross_v,
        )

        out = ARTIFACTS_DIR / "mlx" / args.model / device
        out.mkdir(parents=True, exist_ok=True)
        for name, fn, example in [("encoder", encode, (mel,)), ("decoder_step", step, step_args)]:
            path = out / f"{name}.mlxfn"
            path.unlink(missing_ok=True)
            t = time.perf_counter()
            mx.export_function(str(path), fn, *example)
            report[f"{device}/{name}"] = round(time.perf_counter() - t, 2)

            # Round-trip check: the imported function must reproduce the Python one.
            imported = mx.import_function(str(path))
            expected, actual = fn(*example), imported(*example)
            err = max(float(mx.abs(a - e).max()) for a, e in zip(actual, expected))
            print(f"{path}: {path.stat().st_size / 2**20:.1f} MiB, import max|Δ| {err:.2e}")
            assert err < 1e-4, err
        assert np.abs(np.array(cross_k) - fixture["cross_k"]).max() < 1e-3
    write_json(ARTIFACTS_DIR / "mlx" / "export.json", {"mlx": mx.__version__, "seconds": report})


if __name__ == "__main__":
    main()
