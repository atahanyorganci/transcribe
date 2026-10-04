"""NVIDIA Parakeet TDT: PyTorch ports of the model for coremltools, the export of Parakeet
packages, and `Parakeet`, the Python twin of the Rust decoder.

The package (`docs/spec/parakeet-package.md`, Core ML models) has three models:

* `frontend` (float32, CPU), one function per audio bucket `audio_<samples>`:
  `(audio [n] f32, length [1] i32) -> (mel [1, n_mels, n / 160 + 1] f32, mel_length [1] i32)`,
  NeMo's `FilterbankFeatures` (the STFT as a convolution with a windowed Fourier basis);
* `encoder` (float16, Neural Engine), same functions:
  `(mel, mel_length) -> (enc [1, frames, joint_hidden] f32, enc_length [1] i32)`: dw-striding
  subsampling, conformer layers and the joint's encoder projection, masked to the valid
  length as NeMo masks padded batches (frames before it equal NeMo's unpadded output);
* `decoder` (one greedy TDT step): `(enc [1, joint_hidden] f32, label [1] i32, h, c
  [layers, 1, pred_hidden] f32) -> (logits [1, vocab_size + 1 + num_durations] f16, h_out,
  c_out)`: the prediction network on `label` and the joint on one encoder frame. The host
  picks the best token (blank included) and the best duration independently, and runs the
  TDT loop. Core ML runs this small step on the CPU, where an argmax in the graph cost
  0.06 of its 0.41 ms (REC-0028).

The encoder's relative-position attention scores take the form that runs fastest on the
Neural Engine at each encoder length (MODELS-0003): NeMo's `rel_shift` at 15 s, one 1-D slice
at 5 and 10 s, and a sin/cos rotation without any shift at 30 s.

The Neural Engine runs attention over long inputs poorly (15 s: 26 ms, 30 s: 87 ms,
60 s: 297 ms on an M4), so the encoder stops at 30 s and longer audio is chunked in 30 s
windows. Buckets of 5, 10 and 15 s keep dictation-length audio fast (REC-0028). Not 15 s
chunks: Parakeet v3 switched a 23 s Spanish FLEURS utterance to English in a 15 s chunk
starting mid-sentence.
"""

from __future__ import annotations

import dataclasses
import json
import math
import tempfile
import time
from pathlib import Path

import coremltools as ct
import numpy as np
import torch
import torch.nn.functional as F

from transcribe_models import package as cpkg
from transcribe_models import paths
from transcribe_models import reference as refs
from transcribe_models.decode import parakeet as decode
from transcribe_models.reference import parakeet as rp

# Version of the Core ML models' signatures (`coreml_version` in config.json).
COREML_VERSION = 2
SAMPLE_RATE = 16_000
N_FFT = 512
HOP_LENGTH = 160
WIN_LENGTH = 400
PREEMPH = 0.97
LOG_GUARD = 2.0**-24
NORM_EPS = 1e-5  # added to the per-feature std
LN_EPS = 1e-5
SUBSAMPLING = 8  # an encoder frame is 1,280 samples (80 ms)
ATTN_MASK = -10000.0  # NeMo's INF_VAL
AUDIO_BUCKETS = (5 * SAMPLE_RATE, 10 * SAMPLE_RATE, 15 * SAMPLE_RATE, 30 * SAMPLE_RATE)
# At most a quarter of a chunk (`decode.parakeet.Parakeet.chunks`).
CHUNK_OVERLAP = AUDIO_BUCKETS[-1] // 4
# Encoder frames up to which the relative-position scores are aligned by one 1-D slice, and
# from which by a rotation without any shift; NeMo's `rel_shift` between (MODELS-0003: on
# the Neural Engine, the slice is as fast at 63 frames and 6 % faster at 126 but 2x slower at
# 188; the rotation is 23 % slower at 126 and 18 % faster at 376).
REL_SLICE_MAX_FRAMES = 160
REL_ROTATION_MIN_FRAMES = 300


def rel_position_form(frames: int) -> str:
    """`slice`, `shift` (NeMo's `rel_shift`) or `rotation` for an encoder of `frames`."""
    if frames <= REL_SLICE_MAX_FRAMES:
        return "slice"
    return "rotation" if frames >= REL_ROTATION_MIN_FRAMES else "shift"


def mel_frames(samples: int) -> int:
    """STFT frames of `samples` audio (centered, hop 160): all frames of a padded input."""
    return samples // HOP_LENGTH + 1


def function_name(samples: int) -> str:
    return f"audio_{samples}"


# PyTorch ports -------------------------------------------------------------------------


class Weights(torch.nn.Module):
    """NeMo state-dict tensors (float32) as buffers, with names `.` -> `__`."""

    def __init__(self, sd: dict[str, torch.Tensor], prefixes: tuple[str, ...], clone: bool = True):
        super().__init__()
        for k, v in sd.items():
            if k.startswith(prefixes) and v.dtype.is_floating_point:
                v = v.detach().float()
                # Large checkpoints share the source's float32 tensors instead of copying them.
                self.register_buffer(k.replace(".", "__"), v.clone() if clone else v)

    def p(self, name: str) -> torch.Tensor:
        return getattr(self, name.replace(".", "__"))


def _time_mask(x: torch.Tensor, n: torch.Tensor, axis: int) -> torch.Tensor:
    shape = [1] * x.dim()
    shape[axis] = x.shape[axis]
    keep = (torch.arange(x.shape[axis], dtype=torch.float32) < n).to(x.dtype).reshape(shape)
    return x * keep


class Frontend(torch.nn.Module):
    """NeMo's `FilterbankFeatures` (per-feature normalization, no dither) with the STFT as a
    strided convolution."""

    def __init__(self, sd: dict[str, torch.Tensor]):
        super().__init__()
        window = sd["preprocessor.featurizer.window"].float()
        left = (N_FFT - WIN_LENGTH) // 2  # torch.stft centers a shorter window
        window = F.pad(window, (left, N_FFT - WIN_LENGTH - left)).double()
        n = torch.arange(N_FFT, dtype=torch.float64)
        k = torch.arange(N_FFT // 2 + 1, dtype=torch.float64)[:, None]
        angle = 2 * math.pi * k * n / N_FFT
        basis = torch.cat([torch.cos(angle) * window, -torch.sin(angle) * window])  # [2 * bins, n_fft]
        self.register_buffer("basis", basis.float()[:, None, :])
        self.register_buffer("filters", sd["preprocessor.featurizer.fb"][0].float())  # [n_mels, bins]

    def forward(self, audio: torch.Tensor, length: torch.Tensor):
        n = audio.shape[0]
        x = torch.cat([audio[:1], audio[1:] - PREEMPH * audio[:-1]])
        x = x * (torch.arange(n, dtype=torch.float32) < length.float()).float()
        pad = N_FFT // 2
        spectrum = F.conv1d(F.pad(x[None, None], (pad, pad)), self.basis, stride=HOP_LENGTH)  # [1, 2B, T]
        bins = self.filters.shape[1]
        power = spectrum[:, :bins] ** 2 + spectrum[:, bins:] ** 2
        mel = torch.log(torch.matmul(self.filters, power) + LOG_GUARD)  # [1, n_mels, T]
        valid = torch.div(length, HOP_LENGTH, rounding_mode="floor")
        count = valid.float()
        mask = (torch.arange(mel.shape[2], dtype=torch.float32) < count).float()[None, None]
        reference = mel[:, :, :1]
        mean = reference + ((mel - reference) * mask).sum(-1, keepdim=True) / torch.clamp(count, min=1.0)
        variance = (((mel - mean) * mask) ** 2).sum(-1, keepdim=True) / (count - 1.0)
        std = torch.sqrt(variance) * (count > 1).float() + NORM_EPS
        return ((mel - mean) / std) * mask, valid.to(torch.int32)


class Encoder(Weights):
    """NeMo's encoder after the front end and the joint's encoder projection: `(mel [1, n_mels, T], mel_length [1])`
    -> `(enc [1, T', joint_hidden], enc_length [1])`, batch norms folded."""

    def __init__(self, sd: dict[str, torch.Tensor], dims: rp.Dims):
        super().__init__(sd, ("encoder.", "joint.enc."))
        self.dims = dims
        for i in range(dims.n_layers):
            b = f"encoder.layers.{i}.conv.batch_norm"
            scale = self.p(f"{b}.weight") / torch.sqrt(self.p(f"{b}.running_var") + 1e-5)
            self.register_buffer(f"bn_scale_{i}", scale)
            self.register_buffer(f"bn_shift_{i}", self.p(f"{b}.bias") - self.p(f"{b}.running_mean") * scale)

    @staticmethod
    def _stage(n: torch.Tensor) -> torch.Tensor:
        return torch.floor((n - 1.0) / 2.0) + 1.0

    def forward(self, mel: torch.Tensor, mel_length: torch.Tensor):
        d = self.dims
        n = mel_length.float()
        x = _time_mask(mel.transpose(1, 2)[:, None], n, 2)  # [1, 1, T, F]
        pe = "encoder.pre_encode.conv"
        x = F.conv2d(x, self.p(f"{pe}.0.weight"), self.p(f"{pe}.0.bias"), stride=2, padding=1)
        n = self._stage(n)
        x = _time_mask(F.relu(x), n, 2)
        for dw, pw in ((2, 3), (5, 6)):
            x = F.conv2d(
                x, self.p(f"{pe}.{dw}.weight"), self.p(f"{pe}.{dw}.bias"), stride=2, padding=1, groups=x.shape[1]
            )
            n = self._stage(n)
            x = F.conv2d(x, self.p(f"{pe}.{pw}.weight"), self.p(f"{pe}.{pw}.bias"))
            x = _time_mask(F.relu(x), n, 2)
        b, c, t, f = x.shape
        x = x.transpose(1, 2).reshape(b, t, c * f)
        x = F.linear(x, self.p("encoder.pre_encode.out.weight"), self.p("encoder.pre_encode.out.bias"))
        pos = self._positions(t)
        key = (torch.arange(t, dtype=torch.float32) < n).reshape(1, 1, 1, t)
        for i in range(d.n_layers):
            x = self._layer(i, x, pos, key, n)
        enc = F.linear(x, self.p("joint.enc.weight"), self.p("joint.enc.bias"))
        return enc, n.to(torch.int32)

    def _positions(self, t: int) -> torch.Tensor:
        d = self.dims.d_model
        positions = torch.arange(t - 1, -t, -1, dtype=torch.float32)[:, None]
        div = torch.exp(torch.arange(0, d, 2, dtype=torch.float32) * -(math.log(10000.0) / d))
        angles = positions * div
        return torch.stack([torch.sin(angles), torch.cos(angles)], dim=-1).reshape(2 * t - 1, d)

    def _ln(self, name: str, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, (self.dims.d_model,), self.p(f"{name}.weight"), self.p(f"{name}.bias"), LN_EPS)

    def _ff(self, name: str, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(x, self.p(f"{name}.linear1.weight"))
        return F.linear(y * torch.sigmoid(y), self.p(f"{name}.linear2.weight"))

    def _attention(self, name: str, x: torch.Tensor, pos: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
        _, t, d = x.shape
        h = self.dims.n_heads
        dk = d // h

        def heads(y):
            return y.reshape(1, -1, h, dk).transpose(1, 2)  # [1, h, n, dk]

        q = heads(F.linear(x, self.p(f"{name}.linear_q.weight")))
        k = heads(F.linear(x, self.p(f"{name}.linear_k.weight")))
        v = heads(F.linear(x, self.p(f"{name}.linear_v.weight")))
        q_u = q + self.p(f"{name}.pos_bias_u")[None, :, None, :]
        q_v = q + self.p(f"{name}.pos_bias_v")[None, :, None, :]
        bd = self._relative_scores(name, q_v, pos, t)  # [1, h, t, t]
        scores = (q_u @ k.transpose(-1, -2) + bd) * dk**-0.5
        scores = torch.where(key > 0, scores, torch.full_like(scores, ATTN_MASK))
        out = torch.softmax(scores, dim=-1) @ v
        return F.linear(out.transpose(1, 2).reshape(1, t, d), self.p(f"{name}.linear_out.weight"))

    def _relative_scores(self, name: str, q_v: torch.Tensor, pos: torch.Tensor, t: int) -> torch.Tensor:
        """The relative-position scores `bd[i, j] = q_v[i] . linear_pos(pe(i - j))` per head
        (`[1, h, t, t]`), in the form `rel_position_form(t)` picks; the three are equal in
        real arithmetic."""
        d, h = self.dims.d_model, self.dims.n_heads
        dk = d // h
        w = self.p(f"{name}.linear_pos.weight")  # [d, d]
        form = rel_position_form(t)
        if form == "rotation":
            # pe(r) interleaves sin(r w_k) and cos(r w_k); with u = q_v W_pos (columns even,
            # then odd), sin/cos of i - j split into products of sin/cos of i and of j:
            # bd = [a | b] @ [cos(j w) | sin(j w)]^T, a = u_even sin(i w) + u_odd cos(i w),
            # b = u_odd sin(i w) - u_even cos(i w).
            order = torch.cat([torch.arange(0, d, 2), torch.arange(1, d, 2)])
            u = q_v @ w[:, order].reshape(h, dk, d)  # [1, h, t, d]
            omega = torch.exp(torch.arange(0, d, 2, dtype=torch.float64) * -(math.log(10000.0) / d))
            angles = torch.arange(t, dtype=torch.float64)[:, None] * omega  # [t, d / 2]
            sin, cos = torch.sin(angles).float(), torch.cos(angles).float()
            even, odd = u[..., : d // 2], u[..., d // 2 :]
            ab = torch.cat([even * sin + odd * cos, odd * sin - even * cos], dim=-1)
            return ab @ torch.cat([cos, sin], dim=-1).T
        pp = F.linear(pos[None], w).reshape(1, -1, h, dk).transpose(1, 2)  # [1, h, 2t - 1, dk]
        bd = q_v @ pp.transpose(-1, -2)  # [1, h, t, 2t - 1]
        if form == "slice":
            # bd[i, t - 1 - i + j] is at flat index t - 1 + i (2t - 2) + j of [t, 2t - 1].
            flat = bd.reshape(1, h, t * (2 * t - 1))[..., t - 1 : t - 1 + t * (2 * t - 2)]
            return flat.reshape(1, h, t, 2 * t - 2)[..., :t]
        # NeMo's rel_shift: bd[i, t - 1 - i + j], the score for relative position i - j.
        return F.pad(bd, (1, 0)).reshape(1, h, 2 * t, t)[:, :, 1:].reshape(1, h, t, 2 * t - 1)[..., :t]

    def _conv(self, i: int, name: str, x: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
        y = F.linear(x, self.p(f"{name}.pointwise_conv1.weight")[:, :, 0])
        a, b = y.chunk(2, dim=-1)
        y = _time_mask(a * torch.sigmoid(b), n, 1).transpose(1, 2)  # [1, d, t]
        k = self.dims.conv_kernel
        y = F.conv1d(y, self.p(f"{name}.depthwise_conv.weight"), padding=(k - 1) // 2, groups=y.shape[1])
        y = y * getattr(self, f"bn_scale_{i}")[None, :, None] + getattr(self, f"bn_shift_{i}")[None, :, None]
        y = (y * torch.sigmoid(y)).transpose(1, 2)
        return F.linear(y, self.p(f"{name}.pointwise_conv2.weight")[:, :, 0])

    def _layer(self, i: int, x, pos, key, n):
        b = f"encoder.layers.{i}"
        x = x + 0.5 * self._ff(f"{b}.feed_forward1", self._ln(f"{b}.norm_feed_forward1", x))
        x = x + self._attention(f"{b}.self_attn", self._ln(f"{b}.norm_self_att", x), pos, key)
        x = x + self._conv(i, f"{b}.conv", self._ln(f"{b}.norm_conv", x), n)
        x = x + 0.5 * self._ff(f"{b}.feed_forward2", self._ln(f"{b}.norm_feed_forward2", x))
        return self._ln(f"{b}.norm_out", x)


class Decoder(Weights):
    """One greedy TDT step without the loop state (`decode.parakeet.Parakeet.decode` keeps
    it): the joint's logits, token logits (blank last) then duration logits."""

    def __init__(self, sd: dict[str, torch.Tensor], dims: rp.Dims):
        super().__init__(sd, ("decoder.", "joint.pred.", "joint.joint_net."))
        self.dims = dims

    def forward(self, enc: torch.Tensor, label: torch.Tensor, h: torch.Tensor, c: torch.Tensor):
        d = self.dims
        x = F.embedding(label, self.p("decoder.prediction.embed.weight"))  # [1, H]; blank is zeros
        hs, cs = [], []
        r = "decoder.prediction.dec_rnn.lstm"
        for layer in range(d.pred_layers):
            gates = F.linear(x, self.p(f"{r}.weight_ih_l{layer}"), self.p(f"{r}.bias_ih_l{layer}")) + F.linear(
                h[layer], self.p(f"{r}.weight_hh_l{layer}"), self.p(f"{r}.bias_hh_l{layer}")
            )
            i, f, g, o = gates.chunk(4, dim=-1)
            c_new = torch.sigmoid(f) * c[layer] + torch.sigmoid(i) * torch.tanh(g)
            x = torch.sigmoid(o) * torch.tanh(c_new)
            hs.append(x)
            cs.append(c_new)
        g = F.linear(x, self.p("joint.pred.weight"), self.p("joint.pred.bias"))
        z = F.relu(enc + g)
        logits = F.linear(z, self.p("joint.joint_net.2.weight"), self.p("joint.joint_net.2.bias"))
        return logits, torch.stack(hs), torch.stack(cs)


# Conversion ----------------------------------------------------------------------------


def convert(module: torch.nn.Module, example: tuple, inputs: list, outputs: list, precision, out: Path) -> Path:
    """Traces `module` with `example` and converts it to an ML program at `out`."""
    module = module.eval()
    with torch.inference_mode():
        exported = torch.export.export(module, example).run_decompositions({})
    model = ct.convert(
        exported,
        inputs=inputs,
        outputs=outputs,
        minimum_deployment_target=cpkg.TARGET,
        compute_precision=precision,
        skip_model_load=True,
    )
    model.save(str(out))
    return out


# Package name suffix per encoder compression (`package.COMPRESSION`); 6-bit
# palettes are the default (REC-0017; measured in REC-0011).
SUFFIX = {"pal6": "", "int8": "-int8", "fp16": "-fp16"}


def convert_models(nemo, tmp: Path, decoder_units: str, compression: str = "pal6") -> list[cpkg.Model]:
    """The three models; `compression` applies to the encoder (the decoder step is 33 MB and
    limited by per-call latency, so it stays float16)."""
    sd = {k: v.detach() for k, v in nemo.state_dict().items()}
    dims = rp.dims_of(nemo)
    i32 = np.int32
    frontends, encoders = {}, {}
    frontend, encoder = Frontend(sd), Encoder(sd, dims)
    palettes = cpkg.KMeansPalettes(6)
    for samples in AUDIO_BUCKETS:
        name = function_name(samples)
        frames = mel_frames(samples)
        frontends[name] = convert(
            frontend,
            (torch.zeros(samples), torch.tensor([samples], dtype=torch.int32)),
            [ct.TensorType("audio", shape=(samples,)), ct.TensorType("length", shape=(1,), dtype=i32)],
            [ct.TensorType("mel"), ct.TensorType("mel_length", dtype=i32)],
            ct.precision.FLOAT32,
            tmp / f"frontend_{samples}.mlpackage",
        )
        encoders[name] = convert(
            encoder,
            (torch.zeros(1, dims.n_mels, frames), torch.tensor([frames - 1], dtype=torch.int32)),
            [
                ct.TensorType("mel", shape=(1, dims.n_mels, frames)),
                ct.TensorType("mel_length", shape=(1,), dtype=i32),
            ],
            [ct.TensorType("enc", dtype=np.float32), ct.TensorType("enc_length", dtype=i32)],
            ct.precision.FLOAT16,
            tmp / f"encoder_{samples}.mlpackage",
        )
        encoders[name] = cpkg.compress(
            encoders[name], tmp / f"encoder_{samples}-{compression}.mlpackage", compression, palettes
        )
    state = (dims.pred_layers, 1, dims.pred_hidden)
    decoder = convert(
        Decoder(sd, dims),
        (
            torch.zeros(1, dims.joint_hidden),
            torch.tensor([dims.vocab_size], dtype=torch.int32),
            torch.zeros(state),
            torch.zeros(state),
        ),
        [
            ct.TensorType("enc", shape=(1, dims.joint_hidden)),
            ct.TensorType("label", shape=(1,), dtype=i32),
            ct.TensorType("h", shape=state),
            ct.TensorType("c", shape=state),
        ],
        [
            ct.TensorType("logits", dtype=np.float16),
            ct.TensorType("h_out", dtype=np.float32),
            ct.TensorType("c_out", dtype=np.float32),
        ],
        ct.precision.FLOAT32 if decoder_units == "cpu" else ct.precision.FLOAT16,
        tmp / "decoder.mlpackage",
    )
    names = list(frontends)
    return [
        cpkg.Model("frontend", cpkg.save_multifunction(frontends, tmp / "frontend.mlpackage"), "cpu", names),
        cpkg.Model(
            "encoder",
            cpkg.save_multifunction(encoders, tmp / "encoder.mlpackage"),
            "ane",
            names,
            cpkg.COMPRESSION[compression],
        ),
        cpkg.Model("decoder", decoder, decoder_units),
    ]


# Python twin of the Rust decoder -------------------------------------------------------


class Parakeet(decode.Parakeet):
    """A Parakeet TDT package: the decoding of `decode.parakeet.Parakeet` (chunks, words,
    segments, the greedy TDT loop) with the package's Core ML models; one decoder call per
    greedy step."""

    def __init__(self, directory: Path, compute_units: dict[str, str] | None = None):
        super().__init__(directory)
        units = compute_units or {}
        self.frontends = {
            n: cpkg.load(directory, "frontend", function_name(n), units.get("frontend")) for n in self.buckets
        }
        self.encoders = {
            n: cpkg.load(directory, "encoder", function_name(n), units.get("encoder")) for n in self.buckets
        }
        self.decoder = cpkg.load(directory, "decoder", None, units.get("decoder"))

    def encode(self, samples: np.ndarray) -> decode.Chunk:
        n = next(b for b in self.buckets if b >= len(samples))
        padded = np.zeros(n, np.float32)
        padded[: len(samples)] = samples
        length = np.array([len(samples)], np.int32)
        features = self.frontends[n].predict({"audio": padded, "length": length})
        out = self.encoders[n].predict({"mel": features["mel"], "mel_length": features["mel_length"]})
        frames = int(out["enc_length"].reshape(-1)[0])
        return decode.Chunk(np.asarray(out["enc"], np.float32)[0], frames)

    def initial_state(self) -> tuple[np.ndarray, np.ndarray]:
        d = self.config["dims"]
        shape = (d["pred_layers"], 1, d["pred_hidden"])
        return np.zeros(shape, np.float32), np.zeros(shape, np.float32)

    def step(self, frame: np.ndarray, label: int, state) -> tuple[int, int, tuple[np.ndarray, np.ndarray]]:
        h, c = state
        out = self.decoder.predict({"enc": frame[None], "label": np.array([label], np.int32), "h": h, "c": c})
        if "logits" in out:
            logits = out["logits"].reshape(-1)
            token = int(np.argmax(logits[: self.blank + 1]))
            duration = self.config["durations"][int(np.argmax(logits[self.blank + 1 :]))]
        else:  # coreml_version 1: the decoder chose them
            token, duration = int(out["token"].reshape(-1)[0]), int(out["duration"].reshape(-1)[0])
        return token, duration, (out["h_out"].astype(np.float32), out["c_out"].astype(np.float32))


# Export ----------------------------------------------------------------------------------


def _nemo_encoder(nemo, audio: np.ndarray) -> np.ndarray:
    """NeMo's encoder output and the joint's encoder projection of `audio` (unpadded)."""
    with torch.inference_mode():
        signal, length = torch.from_numpy(audio)[None], torch.tensor([len(audio)])
        mel, mel_len = nemo.preprocessor(input_signal=signal, length=length)
        enc, enc_len = nemo.encoder(audio_signal=mel, length=mel_len)
        return nemo.joint.project_encoder(enc.transpose(1, 2))[0, : int(enc_len)].numpy()


def verify(out: Path, nemo, sd: dict, dims: rp.Dims) -> None:
    """Checks the PyTorch ports against NeMo in float32 (features on JFK; the encoder at
    every encoder length, on JFK or its first part, so every form of the relative-position
    scores is checked), then the package's transcripts of JFK and the long-form clip against
    NeMo's by word error rate (the Neural Engine computes in float16)."""
    from transcribe_models.eval import wer

    audio = refs.reference_audio()
    n = len(audio)
    with torch.inference_mode():
        mel_ref, mel_len = nemo.preprocessor(input_signal=torch.from_numpy(audio)[None], length=torch.tensor([n]))
        padded = torch.zeros(AUDIO_BUCKETS[-1])
        padded[:n] = torch.from_numpy(audio)
        mel, _ = Frontend(sd)(padded, torch.tensor([n], dtype=torch.int32))
    valid = int(mel_len)
    mel_err = float((mel[0, :, :valid] - mel_ref[0, :, :valid]).abs().max())
    print(f"  PyTorch port vs NeMo: features max|Δ| {mel_err:.1e}")
    assert mel_err < 2e-3, "the PyTorch front end differs from NeMo"
    encoder = Encoder(sd, dims)
    exported = Parakeet(out)
    for bucket in AUDIO_BUCKETS:
        piece = audio[: min(n, bucket - SAMPLE_RATE // 2)]
        ref = _nemo_encoder(nemo, piece)
        frames = len(ref)
        padded = torch.zeros(bucket)
        padded[: len(piece)] = torch.from_numpy(piece)
        with torch.inference_mode():
            mel, mel_length = Frontend(sd)(padded, torch.tensor([len(piece)], dtype=torch.int32))
            enc, enc_length = encoder(mel, mel_length)
        assert int(enc_length) == frames, (int(enc_length), frames)
        enc_err = float(np.abs(enc[0, :frames].numpy() - ref).max() / np.abs(ref).max())
        chunk = exported.encode(piece)
        assert chunk.frames == frames, (chunk.frames, frames)
        coreml_err = float(np.abs(chunk.enc[:frames] - ref).max() / np.abs(ref).max())
        t = mel_frames(bucket)
        for _ in range(3):
            t = (t - 1) // 2 + 1
        print(
            f"  {bucket / SAMPLE_RATE:.0f} s ({t} frames, {rel_position_form(t)}): encoder vs NeMo max|Δ|/max "
            f"PyTorch port {enc_err:.1e}, Core ML {coreml_err:.1e}"
        )
        assert enc_err < 1e-3, f"the PyTorch encoder differs from NeMo at {bucket} samples"
    normalize = wer.normalizer("en")
    cases = [("jfk", audio)]
    long = paths.repo_root() / refs.LONG_AUDIO
    if long.exists():
        cases.append(("long", refs.read_wav(long)))
    for label, samples in cases:
        text_ref = rp.nemo_hypothesis(nemo, samples)[0]
        text = exported.transcribe(samples).text
        error = wer.errors(normalize(text_ref), normalize(text)).wer
        print(
            f"  {label} coreml: {text[:110]!r}\n  {label} nemo:   {text_ref[:110]!r}\n  {label} WER vs NeMo {error:.1%}"
        )
        assert error <= refs.SANITY_WER, f"{label}: transcript differs from NeMo's by {error:.1%} of words"


def reference_cases(out: Path) -> dict:
    """`reference.json`: transcripts by the Python twin (Core ML, the package's compute
    units): JFK without and with timestamps; the long-form clip with timestamps."""
    exported = Parakeet(out)
    root = paths.repo_root()
    cases = [(refs.REFERENCE_AUDIO, False), (refs.REFERENCE_AUDIO, True)]
    if (root / refs.LONG_AUDIO).exists():
        cases += [(refs.LONG_AUDIO, True), (refs.LONG_AUDIO, False)]
    results = []
    for audio_path, timestamps in cases:
        transcript = exported.transcribe(refs.read_wav(root / audio_path), timestamps=timestamps)
        results.append(
            {
                "device": "coreml",
                "audio": audio_path,
                "timestamps": timestamps,
                "chunk_samples": None,
                "language": transcript.language,
                "text": transcript.text,
                "segments": [dataclasses.asdict(s) for s in transcript.segments],
            }
        )
    return {"cases": results}


def write_references(out: Path) -> None:
    """Rewrites `out/reference.json` from the package's models (no checkpoint needed)."""
    (out / "reference.json").write_text(json.dumps(reference_cases(out), indent=1, ensure_ascii=False) + "\n")


def terms(name: str) -> cpkg.Terms:
    """License terms of checkpoint `name`'s weights: CC BY 4.0, which asks for the attribution
    "NVIDIA Parakeet TDT 0.6B v2/v3", a link to the license and the changes (in `NOTICE`)."""
    return cpkg.Terms(
        license="CC-BY-4.0",
        text="CC-BY-4.0.txt",
        attribution=f"{rp.TITLES[name]} (https://huggingface.co/nvidia/parakeet-{name}) by NVIDIA, licensed under "
        "the Creative Commons Attribution 4.0 International License (CC BY 4.0, "
        "https://creativecommons.org/licenses/by/4.0/).",
    )


def export(name: str, root: Path, compression: str = "pal6", decoder_units: str = "ane") -> Path:
    """Exports checkpoint `name` (e.g. `tdt-0.6b-v3`) to `root/parakeet-<name><suffix>`
    (`SUFFIX` of the encoder's `compression`), verifies it against NeMo and writes
    `reference.json`."""
    package_name = f"parakeet-{name}{SUFFIX[compression]}"
    print(package_name)
    nemo = rp.load(name)
    sd = {k: v.detach() for k, v in nemo.state_dict().items()}
    dims = rp.dims_of(nemo)
    out = root / package_name
    start = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        models = convert_models(nemo, tmp, decoder_units, compression)
        vocab = rp.vocabulary_file(name, tmp / "vocab.sentencepiece")
        pieces = vocab.read_text(encoding="utf-8").split("\n")[:-1]
        config = {
            "sample_rate": SAMPLE_RATE,
            "hop_length": HOP_LENGTH,
            "subsampling": SUBSAMPLING,
            "coreml_version": COREML_VERSION,
            "dims": dataclasses.asdict(dims),
            "blank": dims.vocab_size,
            "durations": [int(d) for d in nemo.cfg.decoding.durations],
            "max_symbols": int(nemo.cfg.decoding.greedy.get("max_symbols", 10)),
            "audio_buckets": list(AUDIO_BUCKETS),
            "chunk_overlap": CHUNK_OVERLAP,
            "languages": rp.LANGUAGES[name],
            "punctuation": rp.punctuation(pieces),
        }
        manifest = cpkg.write(
            out,
            name=package_name,
            architecture="parakeet-tdt",
            terms=terms(name),
            source=rp.CHECKPOINTS[name],
            config=config,
            vocabulary=("sentencepiece", vocab),
            models=models,
        )
    seconds = round(time.perf_counter() - start, 1)
    verify(out, nemo, sd, dims)
    write_references(out)
    size = cpkg.size(manifest) / 2**20
    print(f"  wrote {out} (Core ML models {size:.0f} MiB; converted in {seconds} s)")
    return out
