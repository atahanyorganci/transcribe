"""Spike: Parakeet's conformer layers in the exporter's layout against the Neural Engine
layout of Apple's "Deploying Transformers on the Apple Neural Engine" (README.md).

    .venv/bin/python spikes/encoder-layout/layers.py <out dir> [--layers 4] [--frames 63 126 376]

Per frame count, three Core ML models (float16, random weights with the checkpoint's
shapes, `--layers` layers, a runtime valid length as the encoder has):

* `current`: the exporter's own code (`parakeet.Encoder._layer`), `x [1, T, C]`, linear
  layers, heads by reshape and transpose, NeMo's `rel_shift` by pad and reshape;
* `ane`: the same layers channels-first, `x [1, C, 1, T]`: 1×1 convolutions for every
  linear layer, layer norm over the channel axis, attention per head (split on channels,
  einsum, no transposes), the depthwise convolution along the last axis;
* `linears`: only the layers' matrix products (as 1×1 convolutions, channels-first) with
  the residual additions, a floor for what the layer's arithmetic needs.

With `--compress pal6 pal4 int8`, also `current` and `linears` with compressed weights
(`<variant>-<compression>_<frames>`: 6- or 4-bit k-means palettes per tensor as the
exporter makes them, or int8 per channel). Checks `ane` against `current` in float32
(PyTorch), and both float16 Core ML models on the Neural Engine against PyTorch float32;
writes `<variant>_<frames>.mlmodelc` into `<out dir>` for `packages/coreml/examples/calls`.
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import coremltools as ct
import numpy as np
import torch
import torch.nn.functional as F

from transcribe_models import package as cpkg
from transcribe_models import parakeet as tp
from transcribe_models.reference import parakeet as rp

DIMS = rp.Dims(
    n_mels=128,
    d_model=1024,
    n_layers=1,
    n_heads=8,
    ff_dim=4096,
    conv_kernel=9,
    subsampling_channels=256,
    pred_hidden=640,
    pred_layers=2,
    joint_hidden=640,
    vocab_size=8192,
    num_durations=5,
)


def random_state_dict(d: rp.Dims, layers: int, seed: int = 0) -> dict[str, torch.Tensor]:
    """NeMo's names and shapes for `layers` conformer layers; weights scaled by fan-in."""
    g = torch.Generator().manual_seed(seed)

    def w(*shape: int, fan_in: int) -> torch.Tensor:
        return torch.randn(*shape, generator=g) / math.sqrt(fan_in)

    def small(*shape: int, around: float = 0.0) -> torch.Tensor:
        return around + 0.1 * torch.randn(*shape, generator=g)

    c, f, h, k = d.d_model, d.ff_dim, d.n_heads, d.conv_kernel
    sd = {}
    for i in range(layers):
        b = f"encoder.layers.{i}"
        for ff in ("feed_forward1", "feed_forward2"):
            sd[f"{b}.{ff}.linear1.weight"] = w(f, c, fan_in=c)
            sd[f"{b}.{ff}.linear2.weight"] = w(c, f, fan_in=f)
        for n in ("norm_feed_forward1", "norm_self_att", "norm_conv", "norm_feed_forward2", "norm_out"):
            sd[f"{b}.{n}.weight"] = small(c, around=1.0)
            sd[f"{b}.{n}.bias"] = small(c)
        for n in ("linear_q", "linear_k", "linear_v", "linear_out", "linear_pos"):
            sd[f"{b}.self_attn.{n}.weight"] = w(c, c, fan_in=c)
        sd[f"{b}.self_attn.pos_bias_u"] = small(h, c // h)
        sd[f"{b}.self_attn.pos_bias_v"] = small(h, c // h)
        sd[f"{b}.conv.pointwise_conv1.weight"] = w(2 * c, c, 1, fan_in=c)
        sd[f"{b}.conv.depthwise_conv.weight"] = w(c, 1, k, fan_in=k)
        sd[f"{b}.conv.pointwise_conv2.weight"] = w(c, c, 1, fan_in=c)
        sd[f"{b}.conv.batch_norm.weight"] = small(c, around=1.0)
        sd[f"{b}.conv.batch_norm.bias"] = small(c)
        sd[f"{b}.conv.batch_norm.running_mean"] = small(c)
        sd[f"{b}.conv.batch_norm.running_var"] = small(c, around=1.0).abs()
    return sd


class Current(torch.nn.Module):
    """The exporter's conformer layers: `(x [1, T, C], length [1]) -> [1, T, C]`."""

    def __init__(self, sd: dict, d: rp.Dims, frames: int, layers: int):
        super().__init__()
        self.encoder = tp.Encoder(sd, dataclasses.replace(d, n_layers=layers))
        self.register_buffer("pos", self.encoder._positions(frames))
        self.frames, self.layers = frames, layers

    def forward(self, x, length):
        n = length.float()
        key = (torch.arange(self.frames, dtype=torch.float32) < n).reshape(1, 1, 1, self.frames)
        for i in range(self.layers):
            x = self.encoder._layer(i, x, self.pos, key, n)
        return x


class Ane(torch.nn.Module):
    """The same layers channels-first: `(x [1, C, 1, T], length [1]) -> [1, C, 1, T]`."""

    def __init__(self, sd: dict, d: rp.Dims, frames: int, layers: int, linears_only: bool = False):
        super().__init__()
        self.d, self.frames, self.layers, self.linears_only = d, frames, layers, linears_only
        for name, value in sd.items():
            value = value.float()
            if value.dim() == 2 and "pos_bias" not in name:
                value = value[:, :, None, None]  # linear -> 1×1 convolution
            elif value.dim() == 3:
                value = value[:, :, None, :] if "depthwise" in name else value[:, :, :, None]
            self.register_buffer(name.replace(".", "__"), value)
        for i in range(layers):
            b = f"encoder.layers.{i}.conv.batch_norm"
            scale = self.p(f"{b}.weight") / torch.sqrt(self.p(f"{b}.running_var") + 1e-5)
            self.register_buffer(f"bn_scale_{i}", scale[None, :, None, None])
            self.register_buffer(
                f"bn_shift_{i}", (self.p(f"{b}.bias") - self.p(f"{b}.running_mean") * scale)[None, :, None, None]
            )
        pos = Current(sd, d, frames, 1).pos  # [2T - 1, C]
        self.register_buffer("pos", pos.T[None, :, None, :].contiguous())  # [1, C, 1, 2T - 1]

    def p(self, name: str) -> torch.Tensor:
        return getattr(self, name.replace(".", "__"))

    def _conv(self, name: str, x):
        return F.conv2d(x, self.p(name))

    def _ln(self, name: str, x):
        mean = x.mean(1, keepdim=True)
        zm = x - mean
        var = (zm * zm).mean(1, keepdim=True)
        w, b = self.p(f"{name}.weight"), self.p(f"{name}.bias")
        return zm * torch.rsqrt(var + tp.LN_EPS) * w[None, :, None, None] + b[None, :, None, None]

    def _ff(self, name: str, x):
        y = self._conv(f"{name}.linear1.weight", x)
        return self._conv(f"{name}.linear2.weight", y * torch.sigmoid(y))

    def _attention(self, name: str, x, key):
        t, h = self.frames, self.d.n_heads
        dk = self.d.d_model // h
        q, k, v = (self._conv(f"{name}.linear_{n}.weight", x) for n in "qkv")  # [1, C, 1, T]
        pp = self._conv(f"{name}.linear_pos.weight", self.pos)  # [1, C, 1, 2T - 1]
        u, w = self.p(f"{name}.pos_bias_u"), self.p(f"{name}.pos_bias_v")
        out = []
        for i in range(h):
            s = slice(i * dk, (i + 1) * dk)
            qh, kh, vh, ph = q[:, s], k[:, s], v[:, s], pp[:, s]  # [1, dk, 1, *]
            # Scores query-major, [1, T_q, 1, T_k]; softmax over the last axis.
            ac = torch.einsum("bchq,bchk->bqhk", qh + u[i][None, :, None, None], kh)
            bd = torch.einsum("bchq,bchp->bqhp", qh + w[i][None, :, None, None], ph)  # [1, T, 1, 2T - 1]
            # rel_shift on [T, 2T - 1] (memory order of [1, T, 1, 2T - 1]): bd[i, T - 1 - i + j].
            bd = F.pad(bd, (1, 0)).reshape(1, 2 * t, 1, t)[:, 1:].reshape(1, t, 1, 2 * t - 1)[..., :t]
            scores = (ac + bd) * dk**-0.5
            scores = torch.where(key > 0, scores, torch.full_like(scores, tp.ATTN_MASK))
            out.append(torch.einsum("bqhk,bchk->bchq", torch.softmax(scores, dim=-1), vh))
        return self._conv(f"{name}.linear_out.weight", torch.cat(out, dim=1))

    def _conv_module(self, i: int, name: str, x, keep):
        y = self._conv(f"{name}.pointwise_conv1.weight", x)
        a, b = y.chunk(2, dim=1)
        y = a * torch.sigmoid(b) * keep
        k = self.d.conv_kernel
        y = F.conv2d(y, self.p(f"{name}.depthwise_conv.weight"), padding=(0, (k - 1) // 2), groups=y.shape[1])
        y = y * getattr(self, f"bn_scale_{i}") + getattr(self, f"bn_shift_{i}")
        return self._conv(f"{name}.pointwise_conv2.weight", y * torch.sigmoid(y))

    def _linears(self, b: str, x):
        """The layer's matrix products only (plus residual additions)."""
        for ff in ("feed_forward1", "feed_forward2"):
            x = x + self._conv(f"{b}.{ff}.linear2.weight", self._conv(f"{b}.{ff}.linear1.weight", x))
        for n in ("q", "k", "v", "out"):
            x = x + self._conv(f"{b}.self_attn.linear_{n}.weight", x)
        y = self._conv(f"{b}.conv.pointwise_conv1.weight", x)[:, : self.d.d_model]
        return x + self._conv(f"{b}.conv.pointwise_conv2.weight", y)

    def forward(self, x, length):
        n = length.float()
        keep = (torch.arange(self.frames, dtype=torch.float32) < n).reshape(1, 1, 1, self.frames)
        for i in range(self.layers):
            b = f"encoder.layers.{i}"
            if self.linears_only:
                x = self._linears(b, x)
                continue
            x = x + 0.5 * self._ff(f"{b}.feed_forward1", self._ln(f"{b}.norm_feed_forward1", x))
            x = x + self._attention(f"{b}.self_attn", self._ln(f"{b}.norm_self_att", x), keep)
            x = x + self._conv_module(i, f"{b}.conv", self._ln(f"{b}.norm_conv", x), keep)
            x = x + 0.5 * self._ff(f"{b}.feed_forward2", self._ln(f"{b}.norm_feed_forward2", x))
            x = self._ln(f"{b}.norm_out", x)
        return x


# Weight compressions to time (`--compress`): name -> (`package.compress` mode, palette bits).
COMPRESSIONS = {"pal6": ("pal6", 6), "pal4": ("pal6", 4), "int8": ("int8", None)}


def compile_model(module: torch.nn.Module, example: tuple, out: Path, compression: str | None = None) -> Path:
    shape = tuple(example[0].shape)
    with torch.inference_mode():
        exported = torch.export.export(module.eval(), example).run_decompositions({})
    model = ct.convert(
        exported,
        inputs=[ct.TensorType("x", shape=shape), ct.TensorType("length", shape=(1,), dtype=np.int32)],
        outputs=[ct.TensorType("y", dtype=np.float32)],
        minimum_deployment_target=cpkg.TARGET,
        compute_precision=ct.precision.FLOAT16,
        skip_model_load=True,
    )
    with tempfile.TemporaryDirectory() as tmp:
        package = Path(tmp) / "model.mlpackage"
        model.save(str(package))
        if compression:
            mode, bits = COMPRESSIONS[compression]
            palettes = cpkg.KMeansPalettes(bits) if bits else None
            package = cpkg.compress(package, Path(tmp) / "compressed.mlpackage", mode, palettes)
        subprocess.run(["xcrun", "coremlcompiler", "compile", str(package), tmp], check=True, capture_output=True)
        shutil.rmtree(out, ignore_errors=True)
        shutil.move(Path(tmp) / f"{package.stem}.mlmodelc", out)
    return out


def error_of(out: Path, name: str, t: int) -> float:
    """Relative error of Core ML model `name` (Neural Engine) against PyTorch float32."""
    data = {k: np.array(v) for k, v in np.load(out / f"reference_{t}.npz").items()}
    model = ct.models.CompiledMLModel(str(out / f"{name}_{t}.mlmodelc"), ct.ComputeUnit.CPU_AND_NE)
    x = data["x"] if name == "current" else data["x"].transpose(0, 2, 1)[:, :, None, :]
    y = model.predict({"x": np.ascontiguousarray(x), "length": data["length"]})["y"]  # strided inputs crash
    y = y if name == "current" else y[:, :, 0, :].transpose(0, 2, 1)
    return float(np.abs(y - data["want"]).max() / np.abs(data["want"]).max())


def check(out: Path, frames: list[int]) -> None:
    """Both float16 Core ML models on the Neural Engine against PyTorch float32, each in its
    own process: coremltools 9 crashes loading a model in the process that converted it, and
    after a few large predictions in one process."""
    print("| frames | ane vs current (PyTorch float32): max difference", end=" ")
    print("| Core ML current vs PyTorch | Core ML ane vs PyTorch |")
    print("|---|---|---|---|")
    for t in frames:
        errors = [
            subprocess.run(
                [sys.executable, __file__, str(out), "--error-of", name, str(t)],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.split()[-1]
            for name in ("current", "ane")
        ]
        diff = float(np.load(out / f"reference_{t}.npz")["diff"])
        print(f"| {t} | {diff:.2e} | {float(errors[0]):.2e} | {float(errors[1]):.2e} |")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--frames", type=int, nargs="+", default=[63, 126, 376])
    ap.add_argument("--check", action="store_true", help="only compare the written models")
    ap.add_argument("--error-of", nargs=2, metavar=("VARIANT", "FRAMES"), help=argparse.SUPPRESS)
    ap.add_argument(
        "--compress",
        nargs="*",
        default=[],
        choices=sorted(COMPRESSIONS),
        help="also write compressed `current` and `linears` models",
    )
    args = ap.parse_args()
    if args.error_of:
        print(error_of(args.out, args.error_of[0], int(args.error_of[1])))
        return
    if args.check:
        check(args.out, args.frames)
        return
    args.out.mkdir(parents=True, exist_ok=True)
    sd = random_state_dict(DIMS, args.layers)
    for t in args.frames:
        torch.manual_seed(t)
        x = torch.randn(1, t, DIMS.d_model)
        length = torch.tensor([t], dtype=torch.int32)
        current, ane = Current(sd, DIMS, t, args.layers), Ane(sd, DIMS, t, args.layers)
        linears = Ane(sd, DIMS, t, args.layers, linears_only=True)
        x_ane = x.transpose(1, 2)[:, :, None, :].contiguous()
        with torch.inference_mode():
            want = current(x, length)
            got = ane(x_ane, length)[:, :, 0, :].transpose(1, 2)
        diff = float((want - got).abs().max())
        for name, module, example in (
            ("current", current, (x, length)),
            ("ane", ane, (x_ane, length)),
            ("linears", linears, (x_ane, length)),
        ):
            compile_model(module, example, args.out / f"{name}_{t}.mlmodelc")
            if name != "ane":
                for c in args.compress:
                    compile_model(module, example, args.out / f"{name}-{c}_{t}.mlmodelc", c)
        np.savez(args.out / f"reference_{t}.npz", x=x.numpy(), length=length.numpy(), want=want.numpy(), diff=diff)
    subprocess.run([sys.executable, __file__, str(args.out), "--check", "--frames", *map(str, args.frames)], check=True)


if __name__ == "__main__":
    main()
