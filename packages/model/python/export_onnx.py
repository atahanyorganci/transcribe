"""Export the static-shape Whisper graphs to ONNX and validate them with ONNX Runtime.

Writes `artifacts/onnx/<model>/{encoder,decoder_step}.onnx` plus `export.json`.
Requires fixtures (`uv run make_fixtures.py`) for the ONNX Runtime parity check.

The default (`--attention sdpa --opset 23`) emits native ONNX `Attention` nodes, which
burn-onnx lowers to `burn::tensor::module::attention`. `--attention manual --opset 20`
keeps attention decomposed (MatMul/Mul/Softmax/MatMul); burn-onnx 0.21 does not coalesce
that variant because the exporter fuses the head-split and K^T transposes into one
`perm=[0,2,3,1]`, so it is useful as an ablation of Burn's attention kernel.

Usage: uv run export_onnx.py [--model tiny.en] [--opset 23] [--attention sdpa|manual] [--out DIR]
"""

from __future__ import annotations

import argparse
import collections
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from safetensors.numpy import load_file

import whisper_static as ws
from common import fixtures_dir, onnx_dir, write_json


def export(module: torch.nn.Module, args: tuple, path: Path, inputs, outputs, opset: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        module,
        args,
        str(path),
        input_names=inputs,
        output_names=outputs,
        opset_version=opset,
        dynamo=True,
        external_data=False,
        optimize=True,
    )
    model = onnx.load(str(path))
    onnx.checker.check_model(model, full_check=True)
    ops = collections.Counter(node.op_type for node in model.graph.node)
    size = path.stat().st_size / 2**20
    print(f"{path.name}: {size:.1f} MiB, opset {opset}, {sum(ops.values())} nodes")
    print("  " + ", ".join(f"{op}×{n}" for op, n in sorted(ops.items())))
    return dict(ops)


def check_with_ort(out: Path, model_name: str) -> None:
    fixtures = load_file(str(fixtures_dir(model_name) / "jfk.safetensors"))
    options = ort.SessionOptions()
    encoder = ort.InferenceSession(str(out / "encoder.onnx"), options, ["CPUExecutionProvider"])
    step = ort.InferenceSession(str(out / "decoder_step.onnx"), options, ["CPUExecutionProvider"])

    cross_k, cross_v = encoder.run(None, {"mel": fixtures["mel"]})
    err = max(
        np.abs(cross_k - fixtures["cross_k"]).max(), np.abs(cross_v - fixtures["cross_v"]).max()
    )
    print(f"ort encoder max|Δ| = {err:.3e}")
    assert err < 1e-3, err

    tokens = fixtures["tokens"]
    shape = (cross_k.shape[0], 1, 448, cross_k.shape[-1])
    self_k = np.zeros(shape, np.float32)
    self_v = np.zeros(shape, np.float32)
    worst = 0.0
    for offset, token in enumerate(tokens):
        logits, self_k, self_v = step.run(
            None,
            {
                "tokens": np.array([[token]], np.int32),
                "offset": np.array([offset], np.int32),
                "self_k": self_k,
                "self_v": self_v,
                "cross_k": cross_k,
                "cross_v": cross_v,
            },
        )
        worst = max(worst, float(np.abs(logits[0, -1] - fixtures["step_logits"][offset]).max()))
        if offset + 1 < len(tokens):
            predicted = int(logits[0, -1].argmax())
            if offset + 1 >= 2:  # after the prompt, teacher-forced tokens must match
                assert predicted == tokens[offset + 1], (offset, predicted, tokens[offset + 1])
    print(f"ort decoder max|Δlogits| = {worst:.3e} over {len(tokens)} steps (tokens match)")
    assert worst < 1e-2, worst


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="tiny.en")
    parser.add_argument("--opset", type=int, default=23)
    parser.add_argument("--attention", choices=["manual", "sdpa"], default="sdpa")
    parser.add_argument("--out", type=Path, help="output directory (default: artifacts/onnx/<model>)")
    args = parser.parse_args()

    model = ws.load(args.model)
    d = model.dims
    sdpa = args.attention == "sdpa"
    encoder = ws.Encoder(model, sdpa=sdpa).eval()
    step = ws.DecoderStep(model, sdpa=sdpa).eval()
    out = args.out or onnx_dir(args.model)

    mel = torch.zeros(1, d.n_mels, 3000)
    enc_ops = export(
        encoder, (mel,), out / "encoder.onnx", ["mel"], ["cross_k", "cross_v"], args.opset
    )

    cross_k, cross_v = encoder(mel)
    self_k, self_v = ws.empty_cache(model)
    step_args = (
        torch.zeros(1, 1, dtype=ws.INDEX_DTYPE),
        torch.zeros(1, dtype=ws.INDEX_DTYPE),
        self_k,
        self_v,
        cross_k,
        cross_v,
    )
    dec_ops = export(
        step,
        step_args,
        out / "decoder_step.onnx",
        ["tokens", "offset", "self_k", "self_v", "cross_k", "cross_v"],
        ["logits", "new_self_k", "new_self_v"],
        args.opset,
    )

    check_with_ort(out, args.model)
    write_json(
        out / "export.json",
        {
            "model": args.model,
            "opset": args.opset,
            "attention": args.attention,
            "torch": torch.__version__,
            "onnx": onnx.__version__,
            "ops": {"encoder": enc_ops, "decoder_step": dec_ops},
        },
    )


if __name__ == "__main__":
    main()
