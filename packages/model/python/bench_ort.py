"""ONNX Runtime benchmarks of the exact ONNX files Burn imports (see `bench_common.py`).

Providers: `cpu` (CPUExecutionProvider) and `coreml` (CoreMLExecutionProvider, MLProgram,
all compute units, CPU fallback for unsupported nodes). ONNX Runtime returns host arrays,
so every step round-trips through NumPy (including the argmax in `decode`); this is
inherent to its Python API and noted in the report.

Usage: uv run bench_ort.py --provider cpu [--onnx-dir DIR] [--out results.jsonl]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort

import bench_common as bc
from common import ARTIFACTS_DIR, onnx_dir


def providers(name: str, cache: Path) -> list:
    if name == "cpu":
        return ["CPUExecutionProvider"]
    cache.mkdir(parents=True, exist_ok=True)
    return [
        (
            "CoreMLExecutionProvider",
            {
                "ModelFormat": "MLProgram",
                "MLComputeUnits": "ALL",
                "RequireStaticInputShapes": "1",
                "ModelCacheDirectory": str(cache),
            },
        ),
        "CPUExecutionProvider",
    ]


class OrtRunner:
    def __init__(self, args):
        directory = args.onnx_dir or onnx_dir(args.model)
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        cache = ARTIFACTS_DIR / "ort-coreml-cache" / directory.name
        chosen = providers(args.provider, cache)
        self.encoder = ort.InferenceSession(str(directory / "encoder.onnx"), options, chosen)
        self.decoder = ort.InferenceSession(str(directory / "decoder_step.onnx"), options, chosen)
        shape = self.decoder.get_inputs()[2].shape  # self_k
        self.cache_shape = tuple(int(d) for d in shape)

    def mel(self, mel: np.ndarray):
        return mel

    def encode(self, mel):
        return tuple(self.encoder.run(None, {"mel": mel}))

    def empty_cache(self):
        return np.zeros(self.cache_shape, np.float32), np.zeros(self.cache_shape, np.float32)

    def token(self, token: int):
        return np.array([[token]], np.int32)

    def offset(self, offset: int):
        return np.array([offset], np.int32)

    def step(self, token, offset, self_k, self_v, cross_k, cross_v):
        return tuple(
            self.decoder.run(
                None,
                {
                    "tokens": token,
                    "offset": offset,
                    "self_k": self_k,
                    "self_v": self_v,
                    "cross_k": cross_k,
                    "cross_v": cross_v,
                },
            )
        )

    def argmax_device(self, logits):
        return logits.argmax(-1).astype(np.int32)

    def argmax_host(self, logits) -> int:
        return int(logits[0, -1].argmax())

    def to_numpy(self, x):
        return x

    def sync(self, *arrays):
        pass

    def pipeline(self, *arrays):
        pass


def main() -> None:
    parser = argparse.ArgumentParser()
    bc.add_arguments(parser)
    parser.add_argument("--provider", choices=["cpu", "coreml"], default="cpu")
    parser.add_argument("--onnx-dir", type=Path)
    args = parser.parse_args()

    suffix = f"-{args.onnx_dir.name}" if args.onnx_dir else ""
    base = {
        "framework": "onnxruntime",
        "config": f"ort-{args.provider}{suffix}",
        "variant": args.variant,
        "backend": f"onnxruntime {ort.__version__} {args.provider}",
        "device": "cpu" if args.provider == "cpu" else "coreml",
        "features": [args.provider],
    }
    try:
        records = bc.run(lambda: OrtRunner(args), base, args)
    except Exception as error:  # noqa: BLE001
        bc.fail(base, error, args.out)
        raise SystemExit(1) from error
    bc.emit(records, args.out)


if __name__ == "__main__":
    main()
