"""Transducer decoder steps on the CPU with int8 weights (REC-0030): the exporter's
quantization, the `decoder.safetensors` weights file of Parakeet TDT, Nemotron and Parakeet
realtime EOU packages (`docs/spec/native-decoder.md`), and the step, which the Rust decoder
(`transcribe_model_darwin`'s `native_decoder`) computes with the same operations in the same
order, so both produce the same bits.

The step: the prediction network (embedding, LSTM layers) on the last label and the joint
(`joint.pred`, ReLU, `joint.joint_net.2`) on one encoder frame (the joint's encoder
projection is in the encoder). Every matrix is int8 with one float32 scale per row; its
input vector is quantized to int8 with one scale at each product, and the integer products
are summed exactly. The joint's last `exact` rows (TDT's duration logits) are float32 on
the unquantized joint input. Everything else is float32 arithmetic in a fixed order, with
`exp` written out (no platform `exp` or `tanh`, which differ between libraries by an ulp).
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

# The manifest's `kind` of the weights file.
KIND = "transducer-int8"
F32 = np.float32


def _bits(*words: int) -> tuple[np.float32, ...]:
    """float32 constants by their bits, as the Rust decoder writes them (a decimal literal can
    round to another float32 through float64)."""
    return tuple(np.array(words, np.uint32).view(F32))


(LOG2E,) = _bits(0x3FB8AA3B)  # log2 e
# ln 2 split so that k * LN2_HI is exact for |k| < 2^15 (Cody and Waite).
LN2_HI, LN2_LO = _bits(0x3F318000, 0xB95E8083)  # 0.693359375, -2.1219444e-4
# e^r on |r| <= ln 2 / 2: Taylor to r^6, highest first: 1/720, 1/120, 1/24, 1/6, 1/2, 1, 1.
EXP_POLY = _bits(0x3AB60B61, 0x3C088889, 0x3D2AAAAB, 0x3E2AAAAB, 0x3F000000, 0x3F800000, 0x3F800000)
EXP_MIN, EXP_MAX = F32(-87.0), F32(88.0)


def exp(x: np.ndarray) -> np.ndarray:
    """e^x in float32: x clamped to [-87, 88], k = rint(x log2 e), r = (x - k ln2_hi) -
    k ln2_lo, e^r by Horner's rule on `EXP_POLY`, times 2^k (exact)."""
    x = np.clip(np.asarray(x, F32), EXP_MIN, EXP_MAX)
    k = np.rint(x * LOG2E)
    r = (x - k * LN2_HI) - k * LN2_LO
    p = np.full_like(r, EXP_POLY[0])
    for c in EXP_POLY[1:]:
        p = p * r + c
    return np.ldexp(p, k.astype(np.int32)).astype(F32)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return F32(1.0) / (F32(1.0) + exp(-x))


def tanh(x: np.ndarray) -> np.ndarray:
    return F32(2.0) * sigmoid(F32(2.0) * x) - F32(1.0)


def quantize(x: np.ndarray) -> tuple[np.ndarray, np.float32]:
    """`x` as int8 with one scale: s = max |x| / 127 (1 for zeros), q = rint(x / s)
    clamped to ±127."""
    x = np.asarray(x, F32)
    m = F32(np.max(np.abs(x)))
    s = m / F32(127.0) if m > 0 else F32(1.0)
    return np.clip(np.rint(x / s), -127, 127).astype(np.int8), F32(s)


def quantize_rows(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rows of `w` as int8 with one scale each (as `quantize`)."""
    w = np.asarray(w, F32)
    m = np.max(np.abs(w), axis=1)
    s = np.where(m > 0, m / F32(127.0), F32(1.0)).astype(F32)
    return np.clip(np.rint(w / s[:, None]), -127, 127).astype(np.int8), s


# Weights file ------------------------------------------------------------------------------

DTYPES = {"I8": np.int8, "F32": np.float32}
NAMES = {np.dtype(np.int8): "I8", np.dtype(np.float32): "F32"}


def write_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    """A safetensors file: an 8-byte little-endian header length, the JSON header (dtype,
    shape, data offsets per tensor, padded with spaces to 8 bytes) and the data."""
    header, offset, blobs = {}, 0, []
    for name, array in tensors.items():
        data = np.ascontiguousarray(array).astype(array.dtype.newbyteorder("<")).tobytes()
        header[name] = {
            "dtype": NAMES[array.dtype],
            "shape": list(array.shape),
            "data_offsets": [offset, offset + len(data)],
        }
        offset += len(data)
        blobs.append(data)
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(text)))
        f.write(text)
        for data in blobs:
            f.write(data)


def read_safetensors(path: Path) -> dict[str, np.ndarray]:
    raw = Path(path).read_bytes()
    (n,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8 : 8 + n])
    base = 8 + n
    out = {}
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        lo, hi = entry["data_offsets"]
        out[name] = np.frombuffer(raw[base + lo : base + hi], DTYPES[entry["dtype"]]).reshape(entry["shape"])
    return out


def decoder_tensors(sd: dict[str, torch.Tensor], exact_rows: int) -> dict[str, np.ndarray]:
    """NeMo's prediction network and joint (float32) as the weights file's tensors:
    `embed.q`/`embed.scale`, per LSTM layer l `lstm.l.ih.q`/`.scale`, `lstm.l.hh.q`/`.scale`,
    `lstm.l.bias` (b_ih + b_hh), `pred.q`/`.scale`/`.bias`, `joint.q`/`.scale`/`.bias` and
    `joint.exact` (the joint's last `exact_rows` rows in float32)."""

    def f32(name: str) -> np.ndarray:
        return sd[name].detach().float().numpy().astype(F32)

    tensors = {}

    def matrix(prefix: str, w: np.ndarray) -> None:
        tensors[f"{prefix}.q"], tensors[f"{prefix}.scale"] = quantize_rows(w)

    matrix("embed", f32("decoder.prediction.embed.weight"))
    r = "decoder.prediction.dec_rnn.lstm"
    layer = 0
    while f"{r}.weight_ih_l{layer}" in sd:
        matrix(f"lstm.{layer}.ih", f32(f"{r}.weight_ih_l{layer}"))
        matrix(f"lstm.{layer}.hh", f32(f"{r}.weight_hh_l{layer}"))
        tensors[f"lstm.{layer}.bias"] = f32(f"{r}.bias_ih_l{layer}") + f32(f"{r}.bias_hh_l{layer}")
        layer += 1
    matrix("pred", f32("joint.pred.weight"))
    tensors["pred.bias"] = f32("joint.pred.bias")
    out = f32("joint.joint_net.2.weight")
    matrix("joint", out)
    tensors["joint.bias"] = f32("joint.joint_net.2.bias")
    tensors["joint.exact"] = np.ascontiguousarray(out[out.shape[0] - exact_rows :])
    return tensors


def write_decoder(path: Path, sd: dict[str, torch.Tensor], exact_rows: int) -> Path:
    write_safetensors(path, decoder_tensors(sd, exact_rows))
    return path


# The step ---------------------------------------------------------------------------------


@dataclass
class Matrix:
    q: np.ndarray  # int8 [rows, cols]
    scale: np.ndarray  # float32 [rows]

    def __post_init__(self):
        # Integer products summed in float64 are exact (|sum| < 2^31 < 2^53) in any order.
        self.exact = self.q.astype(np.float64)

    def apply(self, xq: np.ndarray, xs: np.float32) -> np.ndarray:
        """`(f32(Σ q[r, c] xq[c]) * scale[r]) * xs`."""
        sums = (self.exact @ xq.astype(np.float64)).astype(F32)
        return (sums * self.scale) * xs


@dataclass(frozen=True)
class State:
    """LSTM state `[layers, hidden]` each."""

    h: np.ndarray
    c: np.ndarray


class Decoder:
    """The weights file's step (module docstring)."""

    def __init__(self, path: Path):
        t = read_safetensors(path)
        self.embed = Matrix(t["embed.q"], t["embed.scale"])
        self.layers = []
        while f"lstm.{len(self.layers)}.bias" in t:
            p = f"lstm.{len(self.layers)}"
            ih, hh = Matrix(t[f"{p}.ih.q"], t[f"{p}.ih.scale"]), Matrix(t[f"{p}.hh.q"], t[f"{p}.hh.scale"])
            self.layers.append((ih, hh, t[f"{p}.bias"]))
        self.pred, self.pred_bias = Matrix(t["pred.q"], t["pred.scale"]), t["pred.bias"]
        self.joint, self.joint_bias = Matrix(t["joint.q"], t["joint.scale"]), t["joint.bias"]
        self.exact = t["joint.exact"]
        self.hidden = self.embed.q.shape[1]
        self.outputs = self.joint.q.shape[0]

    def initial_state(self) -> State:
        shape = (len(self.layers), self.hidden)
        return State(np.zeros(shape, F32), np.zeros(shape, F32))

    def predict(self, label: int, state: State) -> tuple[np.ndarray, State]:
        """The prediction network on `label` from `state`: `joint.pred` of its output, and the
        state after `label`."""
        h = self.hidden
        xq, xs = self.embed.q[label], self.embed.scale[label]
        hs, cs = [], []
        for layer, (ih, hh, bias) in enumerate(self.layers):
            hq, hscale = quantize(state.h[layer])
            gates = bias + ih.apply(xq, xs)
            gates = gates + hh.apply(hq, hscale)
            i, f = sigmoid(gates[:h]), sigmoid(gates[h : 2 * h])
            g, o = tanh(gates[2 * h : 3 * h]), sigmoid(gates[3 * h :])
            c = f * state.c[layer] + i * g
            out = o * tanh(c)
            hs.append(out)
            cs.append(c)
            xq, xs = quantize(out)
        return self.pred_bias + self.pred.apply(xq, xs), State(np.stack(hs), np.stack(cs))

    def joint_logits(self, frame: np.ndarray, g: np.ndarray) -> np.ndarray:
        """The joint on one encoder frame and `g`: the logits (`[outputs]`, float32)."""
        z = np.maximum(np.asarray(frame, F32) + g, F32(0.0))
        zq, zs = quantize(z)
        logits = self.joint_bias + self.joint.apply(zq, zs)
        if len(self.exact):
            first = self.outputs - len(self.exact)
            sums = np.cumsum(self.exact * z, axis=1, dtype=F32)[:, -1]  # in order, as the loop
            logits[first:] = self.joint_bias[first:] + sums
        return logits
