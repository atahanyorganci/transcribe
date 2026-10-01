"""Export the static Whisper graphs as ExecuTorch programs (`.pte`) for the Rust engine.

Delegates (`--backend`):
* `xnnpack` — XNNPACK CPU kernels
* `coreml`  — Core ML delegate (fp32 ML Program, all compute units)
* `mps`     — Metal Performance Shaders delegate
* `portable` — no delegate (portable/optimized CPU kernels)

Writes `artifacts/executorch/<model>/<backend>/{encoder,decoder_step}.pte`.

Usage: uv run export_executorch.py [--model tiny.en] [--backend xnnpack,coreml,mps,portable]
"""

from __future__ import annotations

import argparse
import time

import torch
from executorch.exir import to_edge_transform_and_lower

import whisper_static as ws
from bench_torch import example_inputs
from common import ARTIFACTS_DIR, write_json


def partitioners(backend: str) -> list:
    if backend == "xnnpack":
        from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner

        return [XnnpackPartitioner()]
    if backend == "coreml":
        import coremltools as ct
        from executorch.backends.apple.coreml.compiler import CoreMLBackend
        from executorch.backends.apple.coreml.partition import CoreMLPartitioner

        specs = CoreMLBackend.generate_compile_specs(
            compute_precision=ct.precision.FLOAT32,
            minimum_deployment_target=ct.target.macOS15,
            compute_unit=ct.ComputeUnit.ALL,
        )
        return [CoreMLPartitioner(compile_specs=specs)]
    if backend == "mps":
        from executorch.backends.apple.mps import MPSBackend
        from executorch.backends.apple.mps.partition import MPSPartitioner
        from executorch.exir.backend.backend_details import CompileSpec

        return [MPSPartitioner([CompileSpec("use_fp16", bytes([False]))])]
    if backend == "portable":
        return []
    raise ValueError(backend)


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="tiny.en")
    parser.add_argument("--backend", default="xnnpack,coreml,mps,portable")
    args = parser.parse_args()

    model = ws.load(args.model)
    modules = {
        "encoder": ws.Encoder(model, sdpa=False).eval(),
        "decoder_step": ws.DecoderStep(model, sdpa=False).eval(),
    }
    enc_in, step_in = example_inputs(model, torch.device("cpu"))
    inputs = {"encoder": enc_in, "decoder_step": step_in}
    report = {}
    for backend in args.backend.split(","):
        out = ARTIFACTS_DIR / "executorch" / args.model / backend
        out.mkdir(parents=True, exist_ok=True)
        for name, module in modules.items():
            t = time.perf_counter()
            exported = torch.export.export(module, inputs[name], strict=False)
            program = to_edge_transform_and_lower(exported, partitioner=partitioners(backend)).to_executorch()
            path = out / f"{name}.pte"
            path.write_bytes(program.buffer)
            seconds = time.perf_counter() - t
            report[f"{backend}/{name}"] = round(seconds, 2)
            print(f"{path}: {path.stat().st_size / 2**20:.1f} MiB in {seconds:.1f} s")
    import executorch

    write_json(
        ARTIFACTS_DIR / "executorch" / "export.json",
        {"executorch": getattr(executorch, "__version__", "1.4.1"), "torch": torch.__version__, "seconds": report},
    )


if __name__ == "__main__":
    main()
