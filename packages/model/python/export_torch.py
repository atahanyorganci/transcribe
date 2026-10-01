"""Export the static Whisper graphs for libtorch (the Rust `engine-torch`).

Writes, per device (`cpu`, `mps`):
* `artifacts/torch/aoti/<model>/<device>/{encoder,decoder_step}.pt2` — AOTInductor packages
* `artifacts/torch/torchscript/<model>/<device>/{encoder,decoder_step}.pt` — traced modules

Both use fused SDPA attention (`whisper_static` with `sdpa=True`), like the PyTorch benchmarks.

Usage: uv run export_torch.py [--model tiny.en] [--device cpu,mps] [--kind aoti,torchscript]
"""

from __future__ import annotations

import argparse
import time

import torch

import whisper_static as ws
from bench_torch import example_inputs
from common import ARTIFACTS_DIR, write_json


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="tiny.en")
    parser.add_argument("--device", default="cpu,mps")
    parser.add_argument("--kind", default="aoti,torchscript")
    args = parser.parse_args()

    report = {}
    for device in args.device.split(","):
        model = ws.load(args.model).to(device)
        modules = {
            "encoder": ws.Encoder(model, sdpa=True).to(device).eval(),
            "decoder_step": ws.DecoderStep(model, sdpa=True).to(device).eval(),
        }
        enc_in, step_in = example_inputs(model, torch.device(device))
        inputs = {"encoder": enc_in, "decoder_step": step_in}
        for kind in args.kind.split(","):
            out = ARTIFACTS_DIR / "torch" / kind / args.model / device
            out.mkdir(parents=True, exist_ok=True)
            for name, module in modules.items():
                t = time.perf_counter()
                if kind == "aoti":
                    path = out / f"{name}.pt2"
                    path.unlink(missing_ok=True)
                    exported = torch.export.export(module, inputs[name], strict=False)
                    torch._inductor.aoti_compile_and_package(exported, package_path=str(path))
                else:
                    path = out / f"{name}.pt"
                    torch.jit.save(torch.jit.trace(module, inputs[name]), str(path))
                seconds = time.perf_counter() - t
                report[f"{kind}/{device}/{name}"] = round(seconds, 2)
                print(f"{path}: {seconds:.1f} s")
    write_json(ARTIFACTS_DIR / "torch" / "export.json", {"torch": torch.__version__, "seconds": report})


if __name__ == "__main__":
    main()
