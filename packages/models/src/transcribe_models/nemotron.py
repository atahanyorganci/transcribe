"""NVIDIA's cache-aware RNN-T models (Nemotron 3.5 ASR, Parakeet realtime EOU): PyTorch ports
for coremltools, the export of their packages, and `Nemotron`, the Python twin of the Rust
decoder.

The encoder is a cache-aware FastConformer: causal subsampling and convolutions, and
attention limited to `left` frames on the left and chunks of `right + 1` frames (the
lookahead; `reference.nemotron.CHECKPOINTS` lists the contexts each checkpoint was trained
with). Its output for a frame depends on bounded left context only, so the package encodes
audio in windows of N frames (a multiple of the chunk) and carries each layer's attention
input (`left` frames) and convolution input (8 frames) from one window to the next: the
frames equal NeMo's whole-utterance (offline) encoding with that attention context, for
audio of any length, in fixed-size windows. It is NeMo's cache-aware streaming with chunks
of N frames: the package has one window, one chunk of the offline context (1.12 s for
Nemotron, 160 ms for Parakeet realtime EOU), which encodes files window after window and
streams as their audio arrives, so its weights are on the Neural Engine once (REC-0032;
version 2 packages also had offline windows of 98, 196 and 392 frames and a window per
stream context). The caches are inputs
and outputs (3 MB per window), not Core ML states: a multifunction model with states doesn't
load (lesson MODELS-L-0006).

The package (`docs/spec/nemotron-package.md`) has two models and a weights file:

* `frontend` (float32, CPU), one function, the window `window_<N>_chunk_<N>`:
  `(audio [160 (F - 1) + 513] f32, end [1] i32, mel_valid [1] i32) -> mel [1, n_mels, F] f32`
  with F = 8 N + 9 mel frames: NeMo's `FilterbankFeatures` without normalization
  (`normalize: NA`) over a slice of audio; `end` is the slice index where the audio ends
  (pre-emphasized samples from there on are zero) and frames from `mel_valid` on are zero;
* `encoder` (float16, Neural Engine), same functions:
  `(mel, lead [1] i32, mel_valid [1] i32, cached [1] i32, attn_cache [layers, left, d_model]
  f16, conv_cache [layers, d_model, kernel - 1] f16[, prompt [1, num_prompts] f32]) -> (enc
  [1, N, joint_hidden] f32, attn_cache_out, conv_cache_out)`.
  A window is the 9 mel frames before it (the subsampling's receptive field) and 8 N new
  ones; the slice's `lead` frames before the audio (16 in the first window) are masked to
  zero at every subsampling stage, as NeMo's causal padding. The first 2 subsampled frames
  are dropped. Attention sees the last `cached` frames of the attention cache (the frames
  before the window; 0 in the first window, which ignores both caches). Then the language
  prompt fusion (`prompt_kernel`, Nemotron only) and the joint's encoder projection;
* `weights.decoder` (`transducer-int8`, `docs/spec/native-decoder.md`): the prediction
  network and the joint in int8, run natively (`native_decoder`, REC-0030): the prediction
  network once per emitted token, the joint once per frame. Version 2 packages had a Core
  ML `decoder` over blocks of `decoder_frames` frames, `(enc [K, joint_hidden] f32, label
  [1] i32, h, c [layers, 1, pred_hidden] f32) -> (tokens [K] i32, h_out, c_out)`.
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

from transcribe_models import manifest as manifests
from transcribe_models import native_decoder, paths
from transcribe_models import package as cpkg
from transcribe_models import reference as refs
from transcribe_models.decode import nemotron as decode
from transcribe_models.parakeet import Weights, convert
from transcribe_models.reference import nemotron as rn

# Version of the Core ML models' signatures (`coreml_version` in config.json). 2: functions
# `window_<N>_chunk_<C>`, the encoder's `cached` input, optional `prompt`; 3: the decoder step
# in `weights.decoder` (REC-0030).
COREML_VERSION = 3
SAMPLE_RATE = 16_000
N_FFT = 512
HOP_LENGTH = 160
WIN_LENGTH = 400
PREEMPH = 0.97
LOG_GUARD = 2.0**-24
LN_EPS = 1e-5
SUBSAMPLING = 8  # an encoder frame is 1,280 samples (80 ms)
ATTN_MASK = -10000.0  # NeMo's INF_VAL
MEL_CACHE = 9  # mel frames of the previous window the causal subsampling needs
LEAD = 16  # virtual mel frames before the first window (2 subsampled frames)
DROP = 2  # subsampled frames of the mel cache (or lead), dropped
# Frames the greedy loop scans per `block` call (version 2: per Core ML decoder call).
DECODER_FRAMES = 8


def mel_frames(window: int) -> int:
    """Mel frames of a window of `window` encoder frames (with the mel cache or lead)."""
    return SUBSAMPLING * window + MEL_CACHE


def audio_samples(window: int) -> int:
    """Audio samples of a window's frontend input: the mel frames' STFT windows and one
    sample before them for the pre-emphasis."""
    return HOP_LENGTH * (mel_frames(window) - 1) + N_FFT + 1


def function_name(window: int, chunk: int) -> str:
    return f"window_{window}_chunk_{chunk}"


def functions(checkpoint: rn.Checkpoint) -> list[tuple[int, int]]:
    """`(window, chunk)` of every function: one window of one offline chunk, which encodes
    files (window after window, the caches carried: NeMo's offline encoding with that
    context) and streams alike, so the package holds one copy of the weights on the Neural
    Engine (REC-0032, as FluidVoice's models: one chunk size each)."""
    assert checkpoint.streams == (checkpoint.offline,), "streams use the offline context"
    return [(checkpoint.offline + 1, checkpoint.offline + 1)]


# PyTorch ports -------------------------------------------------------------------------


class Frontend(torch.nn.Module):
    """NeMo's `FilterbankFeatures` (no dither, no normalization) over a window's audio slice,
    with the STFT as a strided convolution (no padding: the slice holds the centered frames'
    samples)."""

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

    def forward(self, audio: torch.Tensor, end: torch.Tensor, mel_valid: torch.Tensor):
        x = audio[1:] - PREEMPH * audio[:-1]  # sample i + 1 of the slice
        x = x * ((torch.arange(x.shape[0], dtype=torch.float32) + 1.0) < end.float()).float()
        spectrum = F.conv1d(x[None, None], self.basis, stride=HOP_LENGTH)  # [1, 2B, F]
        bins = self.filters.shape[1]
        power = spectrum[:, :bins] ** 2 + spectrum[:, bins:] ** 2
        mel = torch.log(torch.matmul(self.filters, power) + LOG_GUARD)  # [1, n_mels, F]
        keep = (torch.arange(mel.shape[2], dtype=torch.float32) < mel_valid.float()).float()
        return mel * keep[None, None]


def _stage(n: torch.Tensor) -> torch.Tensor:
    """Frames after one causal stride-2 stage (kernel 3, padding 2 + 1)."""
    return torch.floor(n / 2.0) + 1.0


class Encoder(Weights):
    """One window of NeMo's cache-aware encoder with attention context `[left, chunk - 1]`,
    the prompt fusion and the joint's encoder projection: `(mel [1, n_mels, 8 N + 9], lead
    [1], mel_valid [1], cached [1], attn_cache, conv_cache[, prompt [1, P]])` -> `enc [1, N,
    joint_hidden]` and the caches."""

    def __init__(self, sd: dict[str, torch.Tensor], dims: rn.Dims, left: int, chunk: int, window: int | None = None):
        prefixes = ("encoder.", "joint.enc.") + (("prompt_kernel.",) if dims.num_prompts else ())
        super().__init__(sd, prefixes)
        self.dims = dims
        self.left, self.chunk = left, chunk
        # Sizes are Python constants for conversion; eager calls (`window` None) take them
        # from the input.
        self.window = window
        self.bins = int(sd["encoder.pre_encode.out.weight"].shape[1]) // dims.subsampling_channels

    def subsample(self, mel: torch.Tensor, lead: torch.Tensor, mel_valid: torch.Tensor, frames: int):
        """NeMo's causal dw-striding subsampling (`MaskedConvSequential`): every layer's input
        is zero outside `[lead, valid)` (`lead` virtual frames before the audio, as the
        causal padding; `valid` frames as the length mask), halving at each stride."""
        pe = "encoder.pre_encode.conv"
        lo, hi = lead.float(), mel_valid.float()

        def mask(x, lo, hi, t):
            t = torch.arange(t, dtype=torch.float32)
            return x * ((t >= lo).float() * (t < hi).float()).reshape(1, 1, -1, 1)

        def causal(x, weight, bias, groups=1):
            return F.conv2d(F.pad(x, (2, 1, 2, 1)), weight, bias, stride=2, groups=groups)

        channels = self.dims.subsampling_channels
        x = mask(mel.transpose(1, 2)[:, None], lo, hi, frames)  # [1, 1, T, F]
        x = causal(x, self.p(f"{pe}.0.weight"), self.p(f"{pe}.0.bias"))
        frames = frames // 2 + 1
        lo, hi = torch.floor(lo / 2.0), _stage(hi)
        x = mask(F.relu(x), lo, hi, frames)
        for dw, pw in ((2, 3), (5, 6)):
            x = causal(x, self.p(f"{pe}.{dw}.weight"), self.p(f"{pe}.{dw}.bias"), groups=channels)
            frames = frames // 2 + 1
            lo, hi = torch.floor(lo / 2.0), _stage(hi)
            x = mask(x, lo, hi, frames)
            x = F.conv2d(x, self.p(f"{pe}.{pw}.weight"), self.p(f"{pe}.{pw}.bias"))
            x = mask(F.relu(x), lo, hi, frames)
        x = x.transpose(1, 2).reshape(1, frames, channels * self.bins)
        x = F.linear(x, self.p("encoder.pre_encode.out.weight"), self.p("encoder.pre_encode.out.bias"))
        return x[:, DROP:], hi - DROP  # [1, N, d], valid frames

    def forward(self, mel, lead, mel_valid, cached, attn_cache, conv_cache, prompt=None):
        d = self.dims
        attn_out, conv_out = [], []
        n = self.window or (mel.shape[2] - MEL_CACHE) // SUBSAMPLING
        x, valid = self.subsample(mel, lead, mel_valid, SUBSAMPLING * n + MEL_CACHE)
        cached = cached.float()
        keep = torch.clamp(cached, max=1.0)  # 0: the first window ignores the caches
        length = self.left + n
        pos = _positions(length, d.d_model)
        # Keys: `left` cached frames (window-relative -left..-1), then the window's frames.
        key = torch.arange(length, dtype=torch.float32) - self.left
        query = torch.arange(n, dtype=torch.float32)
        diff = torch.floor(query / self.chunk)[:, None] - torch.floor(key / self.chunk)[None, :]
        # Masks as floats (coremltools converts no boolean `&`, `|`): chunks within the left
        # context (NeMo's `chunked_limited`), keys before the valid length, and the cached
        # keys that hold frames (NeMo's cache length).
        allowed = (diff >= 0).float() * (diff <= self.left // self.chunk).float()
        allowed = allowed * (key[None, :] < valid).float() * (key[None, :] >= -cached).float()
        mask = allowed.reshape(1, 1, n, length) > 0.5
        for i in range(d.n_layers):
            x, a, c = self._layer(i, x, pos, mask, keep, valid, n, attn_cache[i : i + 1], conv_cache[i : i + 1])
            attn_out.append(a)
            conv_out.append(c)
        enc = x
        if d.num_prompts:
            enc = torch.cat([x, prompt[:, None, :].expand(1, n, d.num_prompts)], dim=-1)
            enc = F.relu(F.linear(enc, self.p("prompt_kernel.0.weight"), self.p("prompt_kernel.0.bias")))
            enc = F.linear(enc, self.p("prompt_kernel.2.weight"), self.p("prompt_kernel.2.bias"))
        enc = F.linear(enc, self.p("joint.enc.weight"), self.p("joint.enc.bias"))
        return enc, torch.cat(attn_out), torch.cat(conv_out)

    def _ln(self, name: str, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, (self.dims.d_model,), self.p(f"{name}.weight"), self.p(f"{name}.bias"), LN_EPS)

    def _ff(self, name: str, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(x, self.p(f"{name}.linear1.weight"))
        return F.linear(y * torch.sigmoid(y), self.p(f"{name}.linear2.weight"))

    def _attention(self, name: str, x, pos, mask, keep, t: int, cache):
        d = self.dims.d_model
        h = self.dims.n_heads
        dk = d // h
        kv = torch.cat([cache.float() * keep, x], dim=1)  # [1, L, d]
        length = self.left + t

        def heads(y):
            return y.reshape(1, -1, h, dk).transpose(1, 2)  # [1, h, n, dk]

        q = heads(F.linear(x, self.p(f"{name}.linear_q.weight")))
        k = heads(F.linear(kv, self.p(f"{name}.linear_k.weight")))
        v = heads(F.linear(kv, self.p(f"{name}.linear_v.weight")))
        pp = heads(F.linear(pos[None], self.p(f"{name}.linear_pos.weight")))  # [1, h, 2L - 1, dk]
        q_u = q + self.p(f"{name}.pos_bias_u")[None, :, None, :]
        q_v = q + self.p(f"{name}.pos_bias_v")[None, :, None, :]
        bd = q_v @ pp.transpose(-1, -2)  # [1, h, t, 2L - 1]
        # NeMo's rel_shift, for t queries (the last t of L positions).
        p = 2 * length - 1
        bd = F.pad(bd, (1, 0)).reshape(1, h, p + 1, t)[:, :, 1:].reshape(1, h, t, p)[..., :length]
        scores = (q_u @ k.transpose(-1, -2) + bd) * dk**-0.5
        scores = torch.where(mask, scores, torch.full_like(scores, ATTN_MASK))
        out = torch.softmax(scores, dim=-1) @ v
        return F.linear(out.transpose(1, 2).reshape(1, t, d), self.p(f"{name}.linear_out.weight")), kv[:, t:]

    def _conv(self, name: str, x: torch.Tensor, keep, valid, t: int, cache):
        y = F.linear(x, self.p(f"{name}.pointwise_conv1.weight")[:, :, 0])
        a, b = y.chunk(2, dim=-1)
        frames = torch.arange(t, dtype=torch.float32)
        y = (a * torch.sigmoid(b)) * (frames < valid).float()[None, :, None]
        y = torch.cat([cache.float() * keep, y.transpose(1, 2)], dim=-1)  # [1, d, k - 1 + t]
        new_cache = y[:, :, t:]
        weight = self.p(f"{name}.depthwise_conv.weight")  # [d, 1, kernel]
        if self.window is None:
            # Eager calls (the checks against NeMo): PyTorch's CPU depthwise convolution
            # costs about 9 ms a call whatever the size; the same sums over sliding windows.
            y = (y.unfold(2, weight.shape[2], 1) * weight[None, :, 0, None, :]).sum(-1).transpose(1, 2)
        else:
            y = F.conv1d(y, weight, groups=self.dims.d_model).transpose(1, 2)
        y = self._ln(f"{name}.batch_norm", y)  # conv_norm_type: layer_norm
        y = y * torch.sigmoid(y)
        return F.linear(y, self.p(f"{name}.pointwise_conv2.weight")[:, :, 0]), new_cache

    def _layer(self, i: int, x, pos, mask, keep, valid, t: int, attn_cache, conv_cache):
        b = f"encoder.layers.{i}"
        x = x + 0.5 * self._ff(f"{b}.feed_forward1", self._ln(f"{b}.norm_feed_forward1", x))
        a, attn_cache = self._attention(
            f"{b}.self_attn", self._ln(f"{b}.norm_self_att", x), pos, mask, keep, t, attn_cache
        )
        x = x + a
        c, conv_cache = self._conv(f"{b}.conv", self._ln(f"{b}.norm_conv", x), keep, valid, t, conv_cache)
        x = x + c
        x = x + 0.5 * self._ff(f"{b}.feed_forward2", self._ln(f"{b}.norm_feed_forward2", x))
        return self._ln(f"{b}.norm_out", x), attn_cache, conv_cache


def _positions(length: int, d: int) -> torch.Tensor:
    """NeMo's relative positional encodings for `length` keys: positions length - 1 … -(length - 1)."""
    positions = torch.arange(length - 1, -length, -1, dtype=torch.float32)[:, None]
    div = torch.exp(torch.arange(0, d, 2, dtype=torch.float32) * -(math.log(10000.0) / d))
    angles = positions * div
    return torch.stack([torch.sin(angles), torch.cos(angles)], dim=-1).reshape(2 * length - 1, d)


class Decoder(Weights):
    """The prediction network on `label` and the joint over a block of encoder frames: the
    best token of each frame, without the loop state (`decode.nemotron.Nemotron` keeps it)."""

    def __init__(self, sd: dict[str, torch.Tensor], dims: rn.Dims):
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
        z = F.relu(enc + g)  # [K, joint_hidden]
        logits = F.linear(z, self.p("joint.joint_net.2.weight"), self.p("joint.joint_net.2.bias"))
        tokens = torch.argmax(logits, dim=-1).to(torch.int32)
        return tokens, torch.stack(hs), torch.stack(cs)


# Conversion ----------------------------------------------------------------------------


def convert_models(
    nemo, checkpoint: rn.Checkpoint, tmp: Path, compression: str = "pal6"
) -> tuple[list[cpkg.Model], list[cpkg.Weights]]:
    """The front end and encoder (`compression` applies to the encoder), and the decoder
    step's int8 weights (REC-0030)."""
    sd = {k: v.detach() for k, v in nemo.state_dict().items()}
    dims = rn.dims_of(nemo)
    left = rn.left_context(nemo)
    i32 = np.int32
    frontends, encoders = {}, {}
    frontend = Frontend(sd)
    palettes = cpkg.KMeansPalettes(6)
    for window, chunk in functions(checkpoint):
        name = function_name(window, chunk)
        frames, samples = mel_frames(window), audio_samples(window)
        one = torch.tensor([frames], dtype=torch.int32)
        frontends[name] = convert(
            frontend,
            (torch.zeros(samples), torch.tensor([samples], dtype=torch.int32), one),
            [
                ct.TensorType("audio", shape=(samples,)),
                ct.TensorType("end", shape=(1,), dtype=i32),
                ct.TensorType("mel_valid", shape=(1,), dtype=i32),
            ],
            [ct.TensorType("mel")],
            ct.precision.FLOAT32,
            tmp / f"frontend_{name}.mlpackage",
        )
        caches = (
            torch.zeros(dims.n_layers, left, dims.d_model),
            torch.zeros(dims.n_layers, dims.d_model, dims.conv_kernel - 1),
        )
        example = (
            torch.zeros(1, dims.n_mels, frames),
            torch.tensor([LEAD], dtype=torch.int32),
            one,
            torch.tensor([0], dtype=torch.int32),
            *caches,
        )
        inputs = [
            ct.TensorType("mel", shape=(1, dims.n_mels, frames)),
            ct.TensorType("lead", shape=(1,), dtype=i32),
            ct.TensorType("mel_valid", shape=(1,), dtype=i32),
            ct.TensorType("cached", shape=(1,), dtype=i32),
            ct.TensorType("attn_cache", shape=caches[0].shape, dtype=np.float16),
            ct.TensorType("conv_cache", shape=caches[1].shape, dtype=np.float16),
        ]
        if dims.num_prompts:
            example += (torch.zeros(1, dims.num_prompts),)
            inputs.append(ct.TensorType("prompt", shape=(1, dims.num_prompts)))
        encoders[name] = convert(
            Encoder(sd, dims, left, chunk, window),
            example,
            inputs,
            [
                ct.TensorType("enc", dtype=np.float32),
                ct.TensorType("attn_cache_out", dtype=np.float16),
                ct.TensorType("conv_cache_out", dtype=np.float16),
            ],
            ct.precision.FLOAT16,
            tmp / f"encoder_{name}.mlpackage",
        )
        encoders[name] = cpkg.compress(
            encoders[name], tmp / f"encoder_{name}-{compression}.mlpackage", compression, palettes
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
    ], [
        cpkg.Weights(
            "decoder",
            native_decoder.KIND,
            native_decoder.write_decoder(tmp / "decoder.safetensors", sd, exact_rows=0),
            "the prediction network and the joint in int8 per row",
        )
    ]


# Python twin of the Rust decoder -------------------------------------------------------


class Nemotron(decode.Nemotron):
    """A package: the decoding of `decode.nemotron.Nemotron` (windows, the greedy RNN-T loop,
    language tags, utterance ends, segments, streams) with the package's Core ML models and
    its decoder step (native from `weights.decoder`, version 3, as the Rust decoder; a Core ML
    `decoder`, version 2). The offline windows' functions load with the package, a stream's
    when a stream first uses it (as the Rust decoder's)."""

    def __init__(self, directory: Path, compute_units: dict[str, str] | None = None):
        super().__init__(directory)
        self.units = compute_units or {}
        self.functions: dict[str, tuple] = {}
        d = self.config["dims"]
        self.caches = (
            np.zeros((d["n_layers"], self.config["attention_context"][0], d["d_model"]), np.float16),
            np.zeros((d["n_layers"], d["d_model"], d["conv_kernel"] - 1), np.float16),
        )
        weights = manifests.read(directory).get("weights", {}).get("decoder")
        if weights is not None:
            self.native = native_decoder.Decoder(Path(directory) / weights["path"])
            self._predicted = (None, None, None)  # (label, state, (g, after))
        else:
            self.native = None
            self.decoder = cpkg.load(directory, "decoder", None, self.units.get("decoder"))
        chunk = self.config["attention_context"][1] + 1
        for size in self.windows_sizes:
            self._function(size, chunk)

    def _function(self, size: int, chunk: int) -> tuple:
        name = function_name(size, chunk)
        if name not in self.functions:
            self.functions[name] = tuple(
                cpkg.load(self.directory, model, name, self.units.get(model)) for model in ("frontend", "encoder")
            )
        return self.functions[name]

    def encode_window(self, window: decode.Window, audio: np.ndarray, prompt: np.ndarray | None) -> np.ndarray:
        frontend, encoder = self._function(window.size, window.chunk)
        mel = frontend.predict(
            {
                "audio": window.audio(audio),
                "end": np.array([window.end(len(audio))], np.int32),
                "mel_valid": np.array([window.mel_valid], np.int32),
            }
        )["mel"]
        inputs = {
            "mel": mel,
            "lead": np.array([window.lead], np.int32),
            "mel_valid": np.array([window.mel_valid], np.int32),
            "cached": np.array([window.cached], np.int32),
            "attn_cache": self.caches[0],
            "conv_cache": self.caches[1],
        }
        if prompt is not None:
            inputs["prompt"] = prompt[None].astype(np.float32)
        out = encoder.predict(inputs)
        self.caches = (out["attn_cache_out"].astype(np.float16), out["conv_cache_out"].astype(np.float16))
        return np.asarray(out["enc"], np.float32)[0, : window.valid]

    def initial_state(self):
        if self.native is not None:
            return self.native.initial_state()
        d = self.config["dims"]
        shape = (d["pred_layers"], 1, d["pred_hidden"])
        return np.zeros(shape, np.float32), np.zeros(shape, np.float32)

    def block(self, frames: np.ndarray, label: int, state):
        if self.native is not None:
            return self._native_block(frames, label, state)
        h, c = state
        out = self.decoder.predict({"enc": frames, "label": np.array([label], np.int32), "h": h, "c": c})
        tokens = [int(t) for t in out["tokens"].reshape(-1)]
        return tokens, (out["h_out"].astype(np.float32), out["c_out"].astype(np.float32))

    def _native_block(self, frames: np.ndarray, label: int, state):
        """The native step over the rows up to the first non-blank (the loop reads no
        further; later rows are reported blank). The prediction network runs once per
        (label, state), as the Rust decoder runs it once per emitted token."""
        last_label, last_state, predicted = self._predicted
        if last_label != label or last_state is not state:
            predicted = self.native.predict(label, state)
            self._predicted = (label, state, predicted)
        g, after = predicted
        tokens = [self.blank] * len(frames)
        for k, frame in enumerate(frames):
            tokens[k] = int(np.argmax(self.native.joint_logits(frame, g)))
            if tokens[k] != self.blank:
                break
        return tokens, after


class TorchNemotron(decode.Nemotron):
    """The decoding with the float32 PyTorch ports (no package models): checks the ports, the
    window plans and streams against NeMo."""

    def __init__(self, nemo, sd: dict, dims: rn.Dims, config: dict, vocab: list[str]):
        self.config = config
        self._setup(vocab)
        self.sd, self.dims = sd, dims
        self.left = config["attention_context"][0]
        self.frontend = Frontend(sd)
        self.encoders: dict[int, Encoder] = {}
        self.decoder = Decoder(sd, dims)
        self.caches = (
            torch.zeros(dims.n_layers, self.left, dims.d_model),
            torch.zeros(dims.n_layers, dims.d_model, dims.conv_kernel - 1),
        )

    def encode_window(self, window: decode.Window, audio: np.ndarray, prompt: np.ndarray | None) -> np.ndarray:
        if window.chunk not in self.encoders:
            self.encoders[window.chunk] = Encoder(self.sd, self.dims, self.left, window.chunk)
        with torch.inference_mode():
            mel = self.frontend(
                torch.from_numpy(window.audio(audio)),
                torch.tensor([window.end(len(audio))], dtype=torch.int32),
                torch.tensor([window.mel_valid], dtype=torch.int32),
            )
            enc, *caches = self.encoders[window.chunk](
                mel,
                torch.tensor([window.lead], dtype=torch.int32),
                torch.tensor([window.mel_valid], dtype=torch.int32),
                torch.tensor([window.cached], dtype=torch.int32),
                *self.caches,
                None if prompt is None else torch.from_numpy(prompt[None].astype(np.float32)),
            )
        self.caches = tuple(caches)
        return enc[0, : window.valid].numpy()

    def initial_state(self):
        d = self.config["dims"]
        shape = (d["pred_layers"], 1, d["pred_hidden"])
        return torch.zeros(shape), torch.zeros(shape)

    def block(self, frames: np.ndarray, label: int, state):
        h, c = state
        with torch.inference_mode():
            tokens, h, c = self.decoder(torch.from_numpy(frames), torch.tensor([label], dtype=torch.int32), h, c)
        return [int(t) for t in tokens], (h, c)


def stream_tokens(model: decode.Nemotron, audio: np.ndarray, language: str | None, right: int, push: int) -> list:
    """Every token of a stream with right context `right` fed `push` samples at a time."""
    stream = model.stream(language, latency=(right + 1) * SUBSAMPLING * HOP_LENGTH / SAMPLE_RATE)
    for start in range(0, len(audio), push):
        stream.push(audio[start : start + push])
    stream.finish()
    return stream.all


# Export ----------------------------------------------------------------------------------


def package_config(nemo, checkpoint: rn.Checkpoint) -> dict:
    """`config.json` of a package of `nemo`."""
    dims = rn.dims_of(nemo)
    vocab = rn.pieces(nemo)
    from transcribe_models.reference import parakeet as rp

    eob = vocab.index("<EOB>") if "<EOB>" in vocab else None
    return {
        "sample_rate": SAMPLE_RATE,
        "hop_length": HOP_LENGTH,
        "n_fft": N_FFT,
        "subsampling": SUBSAMPLING,
        "coreml_version": COREML_VERSION,
        "dims": dataclasses.asdict(dims),
        "blank": dims.vocab_size,
        "max_symbols": int(nemo.cfg.decoding.greedy.get("max_symbols", 10)),
        "decoder_frames": DECODER_FRAMES,
        "attention_context": [rn.left_context(nemo), checkpoint.offline],
        "mel_cache": MEL_CACHE,
        "lead": LEAD,
        "drop": DROP,
        "windows": [checkpoint.offline + 1],
        "streams": list(checkpoint.streams),
        "stream_default": checkpoint.stream_default,
        "prompts": rn.prompts(nemo),
        "language_tags": rn.language_tags(vocab),
        "eou": rn.eou_token(vocab),
        "eob": eob,
        "languages": list(checkpoint.languages),
        "punctuation": rp.punctuation(vocab),
    }


def _cases() -> list[tuple[str, np.ndarray]]:
    cases = [("jfk", refs.reference_audio())]
    long = paths.repo_root() / refs.LONG_AUDIO
    if long.exists():
        cases.append(("long", refs.read_wav(long)))
    return cases


def _text(nemo_text: str) -> str:
    """NeMo's text without language tags and utterance ends."""
    return rn.TAG.sub("", nemo_text).replace(rn.EOU, " ").replace("<EOB>", " ")


def same_tokens(model: decode.Nemotron, tokens: list, nemo_tokens: list[int], nemo_frames: list[int]) -> bool:
    """Whether `tokens` (and their frames) equal NeMo's, up to NeMo's first utterance end:
    NeMo decodes without restarts (`decode.nemotron.Greedy`)."""
    reference = list(zip(nemo_tokens, nemo_frames, strict=True))
    end = next((k + 1 for k, (token, _) in enumerate(reference) if token in model.boundaries), None)
    ours = [(t.id, t.frame) for t in tokens]
    return ours == reference if end is None else ours[:end] == reference[:end]


def verify(out: Path, nemo, checkpoint: rn.Checkpoint, torch_twin: TorchNemotron) -> None:
    """Checks the PyTorch ports against NeMo in float32: the encoder output (offline windows
    without restarts) and tokens of JFK and the long-form clip against NeMo's offline
    encoding; and the tokens of streams with each right context (JFK, pushed in pieces)
    against NeMo offline with that context (`same_tokens`). Then the package's transcripts,
    offline and streamed, against NeMo's by word error rate (float16 on the Neural Engine),
    up to NeMo's first utterance end."""
    from transcribe_models.eval import wer

    language = checkpoint.languages[0] if len(checkpoint.languages) == 1 else "en"
    prompt = torch_twin.prompt(language)
    hypotheses: dict[tuple[str, int], tuple] = {}

    def hypothesis(label: str, audio: np.ndarray, right: int) -> tuple:
        """NeMo's offline hypothesis with right context `right` (computed once)."""
        if (label, right) not in hypotheses:
            rn.set_context(nemo, right)
            hypotheses[label, right] = rn.nemo_hypothesis(nemo, audio, language)
            rn.set_context(nemo, checkpoint.offline)
        return hypotheses[label, right]

    for label, audio in _cases():
        with torch.inference_mode():
            extra = {"prompt_indices": torch.tensor([int(np.argmax(prompt))])} if prompt is not None else {}
            signal = torch.from_numpy(audio)[None]
            enc_ref, enc_len = nemo.forward(
                input_signal=signal, input_signal_length=torch.tensor([len(audio)]), **extra
            )
            enc_ref = nemo.joint.project_encoder(enc_ref.transpose(1, 2))[0].numpy()
        enc = np.concatenate([torch_twin.encode_window(w, audio, prompt) for w in torch_twin.windows(len(audio))])
        assert enc.shape[0] == int(enc_len), (enc.shape, int(enc_len))
        err = float(np.abs(enc - enc_ref).max() / np.abs(enc_ref).max())
        _, tokens_ref, frames_ref = hypothesis(label, audio, checkpoint.offline)
        same = same_tokens(torch_twin, torch_twin.tokens(audio, language), tokens_ref, frames_ref)
        print(f"  {label}: PyTorch port vs NeMo: encoder max|Δ|/max {err:.1e}, tokens and frames equal: {same}")
        assert err < 1e-3 and same, "the PyTorch port differs from NeMo"

    jfk = refs.reference_audio()
    for right in checkpoint.streams:
        _, tokens_ref, frames_ref = hypothesis("jfk", jfk, right)
        same = same_tokens(torch_twin, stream_tokens(torch_twin, jfk, language, right, 1000), tokens_ref, frames_ref)
        print(f"  jfk stream [{rn.left_context(nemo)}, {right}]: tokens and frames equal NeMo's: {same}")
        assert same, f"the stream with right context {right} differs from NeMo"

    exported = Nemotron(out)
    normalize = wer.normalizer("en")
    for label, audio in _cases():
        text_ref = hypothesis(label, audio, checkpoint.offline)[0]
        if rn.EOU in text_ref:  # NeMo's transcript stops at the first utterance end
            text_ref = text_ref[: text_ref.index(rn.EOU)]
            text = exported.transcribe(audio, language=language, timestamps=True).segments[0].text
        else:
            text = exported.transcribe(audio, language=language).text
        text_ref = _text(text_ref)
        error = wer.errors(normalize(text_ref), normalize(text)).wer
        print(
            f"  {label} coreml: {text[:110]!r}\n  {label} nemo:   {text_ref[:110]!r}\n  {label} WER vs NeMo {error:.1%}"
        )
        assert error <= refs.SANITY_WER, f"{label}: transcript differs from NeMo's by {error:.1%} of words"
    for right in checkpoint.streams:
        text_ref = _text(hypothesis("jfk", jfk, right)[0])
        tokens = exported.text_tokens(stream_tokens(exported, jfk, language, right, 1000))
        text = exported.vocab.decode([t.id for t in tokens if t.id not in exported.boundaries])
        error = wer.errors(normalize(text_ref), normalize(text)).wer
        print(f"  jfk coreml stream right {right}: WER vs NeMo {error:.1%}")
        assert error <= refs.SANITY_WER, f"stream {right}: transcript differs from NeMo's by {error:.1%} of words"


# Stream references: (audio, right context (None: the default), push size in samples,
# language). Push sizes that aren't multiples of an encoder frame (1,280 samples).
STREAM_CASES = [
    (refs.REFERENCE_AUDIO, None, 1000, None),
    (refs.LONG_AUDIO, "max", 4000, "en"),
    (refs.LONG_AUDIO, "min", 333, None),
]


def stream_case(model: Nemotron, audio: np.ndarray, right: int, push: int, language: str | None) -> dict:
    """A stream's updates (the pushes with committed segments or an utterance end) and its
    final transcript."""
    stream = model.stream(language, latency=(right + 1) * SUBSAMPLING * HOP_LENGTH / SAMPLE_RATE)
    updates = []
    for i, start in enumerate(range(0, len(audio), push)):
        update = stream.push(audio[start : start + push])
        if update.committed or update.end_of_utterance:
            updates.append(
                {
                    "push": i,
                    "committed": [dataclasses.asdict(s) for s in update.committed],
                    "end_of_utterance": update.end_of_utterance,
                    "language": update.language,
                }
            )
    transcript = stream.finish()
    return {
        "right_context": right,
        "push": push,
        "requested_language": language,
        "updates": updates,
        "language": transcript.language,
        "text": transcript.text,
        "segments": [dataclasses.asdict(s) for s in transcript.segments],
        "windows": model.stats.windows,
    }


def reference_cases(out: Path) -> dict:
    """`reference.json`: transcripts by the Python twin (Core ML, the package's compute
    units): JFK without and with timestamps, in English and detected; the long-form clip
    (several windows) with and without timestamps; streams (`STREAM_CASES`)."""
    exported = Nemotron(out)
    root = paths.repo_root()
    english = exported.config["languages"] == ["en"]
    cases = [
        (refs.REFERENCE_AUDIO, False, "en"),
        (refs.REFERENCE_AUDIO, True, "en"),
        (refs.REFERENCE_AUDIO, True, None),
    ]
    if (root / refs.LONG_AUDIO).exists():
        cases += [(refs.LONG_AUDIO, True, "en"), (refs.LONG_AUDIO, False, None)]
    results = []
    for audio_path, timestamps, language in cases:
        transcript = exported.transcribe(refs.read_wav(root / audio_path), language=language, timestamps=timestamps)
        results.append(
            {
                "device": "coreml",
                "audio": audio_path,
                "timestamps": timestamps,
                "requested_language": language,
                "language": transcript.language,
                "text": transcript.text,
                "segments": [dataclasses.asdict(s) for s in transcript.segments],
            }
        )
    streams = []
    contexts = exported.config["streams"]
    for audio_path, right, push, language in STREAM_CASES:
        if not (root / audio_path).exists():
            continue
        right = {None: exported.config["stream_default"], "max": max(contexts), "min": min(contexts)}[right]
        language = "en" if english else language
        case = stream_case(exported, refs.read_wav(root / audio_path), right, push, language)
        streams.append({"device": "coreml", "audio": audio_path, **case})
    return {"cases": results, "streams": streams}


def write_references(out: Path) -> None:
    """Rewrites `out/reference.json` from the package's models (no checkpoint needed)."""
    (out / "reference.json").write_text(json.dumps(reference_cases(out), indent=1, ensure_ascii=False) + "\n")


def terms(checkpoint: rn.Checkpoint) -> cpkg.Terms:
    """License terms of the checkpoint's weights (OpenMDW-1.1 or the NVIDIA Open Model
    License, both of which ask for a copy of the license)."""
    return cpkg.Terms(checkpoint.license, checkpoint.license_text, checkpoint.attribution)


def export(name: str, root: Path, compression: str | None = None) -> Path:
    """Exports checkpoint `name` (a key of `reference.nemotron.CHECKPOINTS`) to
    `root/<package>`, or `root/<package>-<compression>` with a compression other than the
    checkpoint's default; verifies it against NeMo and writes `reference.json`."""
    checkpoint = rn.CHECKPOINTS[name]
    compression = compression or checkpoint.compression
    suffix = "" if compression == checkpoint.compression else f"-{compression}"
    package_name = f"{checkpoint.package}{suffix}"
    print(package_name)
    nemo = rn.load(name)
    sd = {k: v.detach() for k, v in nemo.state_dict().items()}
    config = package_config(nemo, checkpoint)
    vocab = rn.pieces(nemo)
    torch_twin = TorchNemotron(nemo, sd, rn.dims_of(nemo), config, vocab)
    out = root / package_name
    start = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        models, weights = convert_models(nemo, checkpoint, tmp, compression)
        vocab_file = rn.vocabulary_file(nemo, tmp / "vocab.sentencepiece")
        manifest = cpkg.write(
            out,
            name=package_name,
            architecture="nemotron-rnnt",
            terms=terms(checkpoint),
            source=checkpoint.url,
            config=config,
            vocabulary=("sentencepiece", vocab_file),
            models=models,
            weights=weights,
        )
    seconds = round(time.perf_counter() - start, 1)
    start = time.perf_counter()
    verify(out, nemo, checkpoint, torch_twin)
    verified = round(time.perf_counter() - start, 1)
    start = time.perf_counter()
    write_references(out)
    referenced = round(time.perf_counter() - start, 1)
    size = cpkg.size(manifest) / 2**20
    print(
        f"  wrote {out} (Core ML models {size:.0f} MiB; converted in {seconds} s, verified in {verified} s, "
        f"references in {referenced} s)"
    )
    return out
