"""PyTorch benchmarks of the static Whisper graphs (see `bench_common.py`).

Modes:
* `eager`       — plain modules (fused SDPA attention).
* `compile`     — `torch.compile(fullgraph=True, dynamic=False)`, TorchInductor JIT; the first
                  call compiles (reported as cold cost).
* `aoti`        — `torch.export` + AOTInductor `.pt2` packages compiled ahead of time and
                  cached under `artifacts/torch/aoti/`; compile time is reported separately.
* `torchscript` — legacy JIT: `torch.jit.trace` + `torch.jit.freeze`.

Usage: uv run bench_torch.py --device mps --mode compile [--out results.jsonl]
       uv run bench_torch.py --device mps --mode aoti --prepare   # (re)compile packages
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch

import bench_common as bc
import whisper_static as ws
from common import ARTIFACTS_DIR


def example_inputs(model, device):
    d = model.dims
    mel = torch.zeros(1, d.n_mels, 3000, device=device)
    cross = torch.zeros(d.n_text_layer, 1, d.n_audio_ctx, d.n_text_state, device=device)
    self_k, self_v = ws.empty_cache(model, device=device)
    step = (
        torch.zeros(1, 1, dtype=ws.INDEX_DTYPE, device=device),
        torch.zeros(1, dtype=ws.INDEX_DTYPE, device=device),
        self_k,
        self_v,
        cross,
        cross.clone(),
    )
    return (mel,), step


def aoti_dir(args):
    return ARTIFACTS_DIR / "torch" / "aoti" / args.model / args.device


def aoti(module, inputs, path, extra_cold: dict, key: str):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        t = time.perf_counter()
        exported = torch.export.export(module, inputs, strict=False)
        torch._inductor.aoti_compile_and_package(exported, package_path=str(path))
        extra_cold[f"{key}_compile_ms"] = (time.perf_counter() - t) * 1e3
    t = time.perf_counter()
    loaded = torch._inductor.aoti_load_package(str(path))
    extra_cold[f"{key}_package_load_ms"] = (time.perf_counter() - t) * 1e3
    return loaded


class TorchRunner:
    def __init__(self, args):
        self.device = torch.device(args.device)
        self.extra_cold: dict[str, float] = {}
        model = ws.load(args.model).to(self.device)
        encoder = ws.Encoder(model, sdpa=True).to(self.device).eval()
        step = ws.DecoderStep(model, sdpa=True).to(self.device).eval()
        self.dims = model.dims
        self.model = model
        enc_in, step_in = example_inputs(model, self.device)

        if args.mode == "compile":
            kw = dict(fullgraph=True, dynamic=False, mode=args.compile_mode)
            encoder, step = torch.compile(encoder, **kw), torch.compile(step, **kw)
        elif args.mode == "aoti":
            root = aoti_dir(args)
            encoder = aoti(encoder, enc_in, root / "encoder.pt2", self.extra_cold, "encoder")
            step = aoti(step, step_in, root / "decoder_step.pt2", self.extra_cold, "decoder_step")
        elif args.mode == "torchscript":
            t = time.perf_counter()
            encoder = torch.jit.freeze(torch.jit.trace(encoder, enc_in))
            step = torch.jit.freeze(torch.jit.trace(step, step_in))
            self.extra_cold["trace_ms"] = (time.perf_counter() - t) * 1e3
        self.encoder, self.decoder = encoder, step
        self.sync()

    def mel(self, mel: np.ndarray):
        return torch.from_numpy(mel).to(self.device)

    def encode(self, mel):
        return tuple(self.encoder(mel))

    def empty_cache(self):
        return ws.empty_cache(self.model, device=self.device)

    def token(self, token: int):
        return torch.tensor([[token]], dtype=ws.INDEX_DTYPE, device=self.device)

    def offset(self, offset: int):
        return torch.tensor([offset], dtype=ws.INDEX_DTYPE, device=self.device)

    def step(self, token, offset, self_k, self_v, cross_k, cross_v):
        return tuple(self.decoder(token, offset, self_k, self_v, cross_k, cross_v))

    def argmax_device(self, logits):
        return logits.argmax(-1).to(ws.INDEX_DTYPE)

    def argmax_host(self, logits) -> int:
        return int(logits[0, -1].argmax())

    def to_numpy(self, x):
        return x.detach().cpu().numpy()

    def sync(self, *arrays):
        if self.device.type == "mps":
            torch.mps.synchronize()

    def pipeline(self, *arrays):
        pass


def prepare(args, base: dict) -> dict:
    """Compile fresh AOTInductor packages and report the ahead-of-time compile cost."""
    for package in aoti_dir(args).glob("*.pt2"):
        package.unlink()
    runner = TorchRunner(args)
    compile_ms = {k: v for k, v in runner.extra_cold.items() if k.endswith("_compile_ms")}
    print(f"{base['config']} AOT compile: {compile_ms}", file=sys.stderr)
    return {**base, "workload": "compile", "compile": compile_ms, "valid": True}


def main() -> None:
    parser = argparse.ArgumentParser()
    bc.add_arguments(parser)
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--mode", choices=["eager", "compile", "aoti", "torchscript"], default="eager")
    parser.add_argument("--compile-mode", default=None, help="torch.compile mode, e.g. max-autotune")
    parser.add_argument("--prepare", action="store_true", help="AOTI: recompile packages only")
    args = parser.parse_args()
    if args.prepare and args.mode != "aoti":
        parser.error("--prepare only applies to --mode aoti")

    config = f"torch-{args.mode}" + (f"-{args.compile_mode}" if args.compile_mode else "")
    base = {
        "framework": "torch",
        "config": config,
        "variant": args.variant,
        "backend": f"torch {torch.__version__} {args.device}",
        "device": "gpu" if args.device == "mps" else "cpu",
        "features": [args.mode] + ([args.compile_mode] if args.compile_mode else []),
        "threads": torch.get_num_threads(),
    }
    try:
        with torch.inference_mode():
            if args.prepare:
                records = [prepare(args, base)]
            else:
                records = bc.run(lambda: TorchRunner(args), base, args)
    except Exception as error:  # noqa: BLE001 - record unsupported configurations
        bc.fail(base, error, args.out)
        raise SystemExit(1) from error
    bc.emit(records, args.out)


if __name__ == "__main__":
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "0")
    main()
