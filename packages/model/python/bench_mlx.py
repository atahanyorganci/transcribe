"""MLX benchmarks of the static Whisper graphs (see `bench_common.py`, `mlx_static.py`).

Modes: `eager` (lazy graph built per call) and `compile` (`mx.compile`, traced on first
call). Devices: `gpu` (Metal) and `cpu`. The `decode` workload schedules each token with
`mx.async_eval`, MLX's idiomatic way to pipeline generation without host synchronization.

Usage: uv run bench_mlx.py --device gpu --mode compile [--out results.jsonl]
"""

from __future__ import annotations

import argparse
from functools import partial

import mlx.core as mx
import numpy as np

import bench_common as bc
import mlx_static as ms


class MlxRunner:
    def __init__(self, args):
        mx.set_default_device(mx.gpu if args.device == "gpu" else mx.cpu)
        self.params, self.dims = ms.load_params(args.model)
        positions = mx.arange(self.dims.n_text_ctx, dtype=mx.int32)
        encode = partial(ms.encoder, self.params, self.dims)
        step = partial(ms.decoder_step, self.params, self.dims, positions)
        if args.mode == "compile":
            encode, step = mx.compile(encode), mx.compile(step)
        self._encode, self._step = encode, step
        d = self.dims
        self.cache_shape = (d.n_text_layer, 1, d.n_text_ctx, d.n_text_state)

    def mel(self, mel: np.ndarray):
        return mx.array(mel)

    def encode(self, mel):
        return self._encode(mel)

    def empty_cache(self):
        return mx.zeros(self.cache_shape), mx.zeros(self.cache_shape)

    def token(self, token: int):
        return mx.array([[token]], dtype=mx.int32)

    def offset(self, offset: int):
        return mx.array([offset], dtype=mx.int32)

    def step(self, token, offset, self_k, self_v, cross_k, cross_v):
        return self._step(token, offset, self_k, self_v, cross_k, cross_v)

    def argmax_device(self, logits):
        return mx.argmax(logits, axis=-1).astype(mx.int32)

    def argmax_host(self, logits) -> int:
        return int(mx.argmax(logits[0, -1]).item())

    def to_numpy(self, x):
        return np.array(x)

    def sync(self, *arrays):
        mx.eval(*arrays)

    def pipeline(self, *arrays):
        mx.async_eval(*arrays)


def main() -> None:
    parser = argparse.ArgumentParser()
    bc.add_arguments(parser)
    parser.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument("--mode", choices=["eager", "compile"], default="eager")
    args = parser.parse_args()

    base = {
        "framework": "mlx",
        "config": f"mlx-{args.mode}",
        "variant": args.variant,
        "backend": f"mlx {mx.__version__} {args.device}",
        "device": args.device,
        "features": [args.mode],
    }
    try:
        records = bc.run(lambda: MlxRunner(args), base, args)
    except Exception as error:  # noqa: BLE001
        bc.fail(base, error, args.out)
        raise SystemExit(1) from error
    bc.emit(records, args.out)


if __name__ == "__main__":
    main()
