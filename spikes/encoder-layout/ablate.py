"""Spike: where a Parakeet conformer layer's time goes on the Neural Engine at 126 and 376
frames: the exporter's layers (`layers.Current`) with one part removed (README.md).

    .venv/bin/python spikes/encoder-layout/ablate.py <out dir> [--layers 4] [--frames 126 376]

Writes `ablate-<part>_<frames>.mlmodelc` (6-bit palettes, as the package's encoder) for:
`full`; `no-rel-pos` (attention scores without the relative-position term and its
`rel_shift`); `no-shift` (the term without `rel_shift`: its first T columns); `no-attention`;
`no-conv` (no convolution module); and two exact replacements of `rel_shift`: `shift-slice`
(one 1-D slice of the flattened scores from T - 1, reshaped to [T, 2T - 2], its first T
columns) and `shift-gather` (a gather with constant indices T - 1 - i + j); and
`rotation`, the relative-position scores without any shift: NeMo's positions are
sinusoidal, so with `u = (q + pos_bias_v) W_pos` per head (columns even-then-odd),
`bd[i, j] = Σ_k a[i, k] cos(j ω_k) + b[i, k] sin(j ω_k)` where `a = u_even sin(i ω) + u_odd
cos(i ω)` and `b = u_odd sin(i ω) - u_even cos(i ω)`: one matrix product with a constant
`[cos | sin]` (exact in real arithmetic; float32 differences are reported). Times are a separate step, with
`packages/coreml/examples/calls`. The outputs differ by design (timing only).
"""

import argparse
import math
from pathlib import Path

import layers as L
import torch
import torch.nn.functional as F

from transcribe_models import parakeet as tp


def rel_shift(bd: torch.Tensor, t: int) -> torch.Tensor:
    """NeMo's `rel_shift` as the exporter writes it: `bd[..., i, T - 1 - i + j]`."""
    h = bd.shape[1]
    return F.pad(bd, (1, 0)).reshape(1, h, 2 * t, t)[:, :, 1:].reshape(1, h, t, 2 * t - 1)[..., :t]


def shift_slice(bd: torch.Tensor, t: int) -> torch.Tensor:
    """The same: element (i, j) is at flat index T - 1 + i (2T - 2) + j of row-major
    `[T, 2T - 1]`, so one slice from T - 1, rows of 2T - 2, the first T columns."""
    h = bd.shape[1]
    flat = bd.reshape(1, h, t * (2 * t - 1))[..., t - 1 : t - 1 + t * (2 * t - 2)]
    return flat.reshape(1, h, t, 2 * t - 2)[..., :t]


class Ablated(L.Current):
    def __init__(self, sd, d, frames, n_layers, part):
        super().__init__(sd, d, frames, n_layers)
        i, j = torch.arange(frames)[:, None], torch.arange(frames)[None, :]
        self.register_buffer("shift_index", (frames - 1 - i + j).reshape(1, 1, frames, frames))
        dm = d.d_model
        omega = torch.exp(torch.arange(0, dm, 2, dtype=torch.float64) * -(math.log(10000.0) / dm))
        angles = torch.arange(frames, dtype=torch.float64)[:, None] * omega  # [T, C / 2]
        self.register_buffer("sin_i", torch.sin(angles).float())
        self.register_buffer("cos_i", torch.cos(angles).float())
        self.register_buffer(
            "cos_sin_j", torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1).T.float().contiguous()
        )
        self.register_buffer("pe_order", torch.cat([torch.arange(0, dm, 2), torch.arange(1, dm, 2)]))
        self.part = part
        enc = self.encoder
        original = enc._attention

        def attention(name, x, pos, key):
            if part not in ("no-rel-pos", "no-shift", "shift-slice", "shift-gather", "rotation"):
                return original(name, x, pos, key)
            _, t, dm = x.shape
            h = enc.dims.n_heads
            dk = dm // h

            def heads(y):
                return y.reshape(1, -1, h, dk).transpose(1, 2)

            q = heads(F.linear(x, enc.p(f"{name}.linear_q.weight")))
            k = heads(F.linear(x, enc.p(f"{name}.linear_k.weight")))
            v = heads(F.linear(x, enc.p(f"{name}.linear_v.weight")))
            scores = (q + enc.p(f"{name}.pos_bias_u")[None, :, None, :]) @ k.transpose(-1, -2)
            if part == "rotation":
                qv = q + enc.p(f"{name}.pos_bias_v")[None, :, None, :]  # [1, h, T, dk]
                w = enc.p(f"{name}.linear_pos.weight")  # [C, C]: pp = pe @ w.T
                w = w[:, self.pe_order].reshape(h, dk, dm)  # per head, columns even then odd
                u = qv @ w  # [1, h, T, C]
                even, odd = u[..., : dm // 2], u[..., dm // 2 :]
                a = even * self.sin_i + odd * self.cos_i
                b = odd * self.sin_i - even * self.cos_i
                scores = scores + torch.cat([a, b], dim=-1) @ self.cos_sin_j  # [1, h, T, T]
            elif part != "no-rel-pos":
                pp = heads(F.linear(pos[None], enc.p(f"{name}.linear_pos.weight")))
                bd = (q + enc.p(f"{name}.pos_bias_v")[None, :, None, :]) @ pp.transpose(-1, -2)
                if part == "no-shift":
                    bd = bd[..., :t]
                elif part == "shift-slice":
                    bd = shift_slice(bd, t)
                else:
                    bd = torch.gather(bd, 3, self.shift_index.expand(1, h, t, t))
                scores = scores + bd
            scores = torch.where(key > 0, scores * dk**-0.5, torch.full_like(scores, tp.ATTN_MASK))
            out = torch.softmax(scores, dim=-1) @ v
            return F.linear(out.transpose(1, 2).reshape(1, t, dm), enc.p(f"{name}.linear_out.weight"))

        enc._attention = attention
        if part == "no-attention":
            enc._attention = lambda name, x, pos, key: torch.zeros_like(x)
        if part == "no-conv":
            enc._conv = lambda i, name, x, n: torch.zeros_like(x)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--frames", type=int, nargs="+", default=[126, 376])
    args = ap.parse_args()
    sd = L.random_state_dict(L.DIMS, args.layers)
    for t in args.frames:
        x, length = torch.randn(1, t, L.DIMS.d_model), torch.tensor([t], dtype=torch.int32)
        bd = torch.randn(1, 8, t, 2 * t - 1)
        index = Ablated(sd, L.DIMS, t, 1, "full").shift_index.expand(1, 8, t, t)
        assert torch.equal(rel_shift(bd, t), shift_slice(bd, t)), "shift-slice differs"
        assert torch.equal(rel_shift(bd, t), torch.gather(bd, 3, index)), "shift-gather differs"
        with torch.inference_mode():
            want = Ablated(sd, L.DIMS, t, args.layers, "full")(x, length)
            got = Ablated(sd, L.DIMS, t, args.layers, "rotation")(x, length)
        diff = float((want - got).abs().max())
        relative = diff / float(want.abs().max())
        print(f"{t} frames: rotation vs rel_shift (PyTorch float32, {args.layers} layers):", end=" ")
        print(f"max difference {diff:.2e}, relative {relative:.2e}")
        for part in (
            "full",
            "no-rel-pos",
            "no-shift",
            "no-attention",
            "no-conv",
            "shift-slice",
            "shift-gather",
            "rotation",
        ):
            module = Ablated(sd, L.DIMS, t, args.layers, part)
            L.compile_model(module, (x, length), args.out / f"ablate-{part}_{t}.mlmodelc", "pal6")


if __name__ == "__main__":
    main()
