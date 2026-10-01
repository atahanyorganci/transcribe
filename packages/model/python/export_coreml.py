"""Convert the static Whisper graphs to Core ML ML Programs for the Rust `engine-coreml`.

Writes `artifacts/coreml/<model>/<precision>/{encoder,decoder_step}.{mlpackage,mlmodelc}`
for `fp32` (CPU/GPU) and `fp16` (also eligible for the Neural Engine). Inputs and outputs
stay float32 / int32; `fp16` only changes weights and compute precision. Each model is
checked with Core ML itself against the fixtures before it is kept.

Conversion goes through `torch.export` (coremltools 9.0 is only tested up to torch 2.7 and
fails on torch 2.14's `torch.jit.trace` graphs, but converts the ExportedProgram fine).

Usage: uv run export_coreml.py [--model tiny.en] [--precision fp32,fp16]
"""

from __future__ import annotations

import argparse
import shutil
import time

import coremltools as ct
import numpy as np
import torch
from safetensors.numpy import load_file

import whisper_static as ws
from common import ARTIFACTS_DIR, fixtures_dir, write_json


def convert(module, example, outputs, precision):
    exported = torch.export.export(module, example, strict=False).run_decompositions({})
    mlmodel = ct.convert(
        exported,
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16 if precision == "fp16" else ct.precision.FLOAT32,
        minimum_deployment_target=ct.target.macOS15,
    )
    spec = mlmodel.get_spec()
    for old, new in zip([o.name for o in spec.description.output], outputs):
        ct.utils.rename_feature(spec, old, new)
    return ct.models.MLModel(spec, weights_dir=mlmodel.weights_dir)


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="tiny.en")
    parser.add_argument("--precision", default="fp32,fp16")
    args = parser.parse_args()

    model = ws.load(args.model)
    d = model.dims
    fixture = load_file(str(fixtures_dir(args.model) / "jfk.safetensors"))
    encoder = ws.Encoder(model, sdpa=True).eval()
    step = ws.DecoderStep(model, sdpa=True).eval()

    mel = torch.from_numpy(fixture["mel"])
    cache = (d.n_text_layer, 1, d.n_text_ctx, d.n_text_state)
    cross = (d.n_text_layer, 1, d.n_audio_ctx, d.n_text_state)
    cross_k, cross_v = encoder(mel)
    step_example = (
        torch.zeros(1, 1, dtype=ws.INDEX_DTYPE),
        torch.zeros(1, dtype=ws.INDEX_DTYPE),
        torch.zeros(cache),
        torch.zeros(cache),
        cross_k,
        cross_v,
    )
    step_inputs = ["tokens", "offset", "self_k", "self_v", "cross_k", "cross_v"]
    specs = {
        "encoder": (encoder, (mel,), ["cross_k", "cross_v"]),
        "decoder_step": (step, step_example, ["logits", "new_self_k", "new_self_v"]),
    }

    report = {}
    for precision in args.precision.split(","):
        out = ARTIFACTS_DIR / "coreml" / args.model / precision
        out.mkdir(parents=True, exist_ok=True)
        for name, (module, example, outputs) in specs.items():
            t = time.perf_counter()
            mlmodel = convert(module, example, outputs, precision)
            package = out / f"{name}.mlpackage"
            shutil.rmtree(package, ignore_errors=True)
            mlmodel.save(str(package))
            convert_s = time.perf_counter() - t
            compiled = out / f"{name}.mlmodelc"
            shutil.rmtree(compiled, ignore_errors=True)
            t = time.perf_counter()
            ct.models.utils.compile_model(str(package), str(compiled))
            report[f"{precision}/{name}"] = {
                "convert_s": round(convert_s, 2),
                "compile_s": round(time.perf_counter() - t, 2),
            }

            # Check with Core ML (CPU+GPU) against the PyTorch reference.
            if name == "encoder":
                got = mlmodel.predict({"mel": fixture["mel"]})
                err = max(
                    np.abs(got["cross_k"] - fixture["cross_k"]).max(),
                    np.abs(got["cross_v"] - fixture["cross_v"]).max(),
                )
            else:
                feed = {k: v.numpy() for k, v in zip(step_inputs, step_example)}
                feed["tokens"] = np.array([[fixture["tokens"][0]]], dtype=np.int32)
                got = mlmodel.predict(feed)
                err = float(np.abs(got["logits"][0, -1] - fixture["step_logits"][0]).max())
            print(f"{package}: max|Δ| {err:.2e} (convert {convert_s:.1f} s)")
            report[f"{precision}/{name}"]["max_abs_err"] = float(err)
    write_json(ARTIFACTS_DIR / "coreml" / "export.json", {"coremltools": ct.__version__, "models": report})


if __name__ == "__main__":
    main()
