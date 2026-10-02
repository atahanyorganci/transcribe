"""NVIDIA Nemotron 3.5 ASR: PyTorch ports of the model for coremltools, the export of
Nemotron packages, and `Nemotron`, the Python twin of the Rust decoder.

The encoder is a cache-aware FastConformer: causal subsampling and convolutions, and
attention limited to 56 frames on the left and chunks of 14 frames (the 1.12 s lookahead,
`reference.nemotron.ATT_CONTEXT`). Its output for a frame depends on bounded left context
only, so the package encodes audio in windows of N frames (a multiple of the chunk) and
carries each layer's attention input (56 frames) and convolution input (8 frames) from one
window to the next: the frames equal NeMo's whole-utterance (offline) encoding, for audio of
any length, in fixed-size windows. It is NeMo's cache-aware streaming with chunks of N
frames. The caches are inputs and outputs (3 MB per window), not Core ML states: a
multifunction model with states doesn't load (lesson MODELS-L-0006).

The package (`docs/spec/nemotron-package.md`) has three models:

* `frontend` (float32, CPU), one function per window size `window_<N>`:
  `(audio [160 (F - 1) + 513] f32, end [1] i32, mel_valid [1] i32) -> mel [1, n_mels, F] f32`
  with F = 8 N + 9 mel frames: NeMo's `FilterbankFeatures` without normalization
  (`normalize: NA`) over a slice of audio; `end` is the slice index where the audio ends
  (pre-emphasized samples from there on are zero) and frames from `mel_valid` on are zero;
* `encoder` (float16, Neural Engine), same functions:
  `(mel, lead [1] i32, mel_valid [1] i32, prompt [1, num_prompts] f32, attn_cache
  [layers, 56, d_model] f16, conv_cache [layers, d_model, kernel - 1] f16) -> (enc
  [1, N, joint_hidden] f32, attn_cache_out, conv_cache_out)`.
  A window is the 9 mel frames before it (the subsampling's receptive field) and 8 N new
  ones; the first window has `lead` = 16 virtual frames instead (masked to zero at every
  subsampling stage, as NeMo's causal padding) and ignores the caches. The first 2
  subsampled frames are dropped. Then the language prompt fusion (`prompt_kernel`) and the
  joint's encoder projection;
* `decoder`: the prediction network on `label` and the joint over a block of frames,
  `(enc [K, joint_hidden] f32, label [1] i32, h, c [layers, 1, pred_hidden] f32) ->
  (tokens [K] i32, h_out, c_out)`, the best token of each frame. Between emissions the
  prediction network's output doesn't change, so the host scans a block for the first
  non-blank frame in one call instead of one call per frame (the greedy loop's tokens are
  the same); K = `DECODER_FRAMES`.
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
from transcribe_models.decode import nemotron as decode
from transcribe_models.parakeet import Weights, convert
from transcribe_models.reference import nemotron as rn

# Version of the Core ML models' signatures (`coreml_version` in config.json).
COREML_VERSION = 1
SAMPLE_RATE = 16_000
N_FFT = 512
HOP_LENGTH = 160
WIN_LENGTH = 400
PREEMPH = 0.97
LOG_GUARD = 2.0**-24
LN_EPS = 1e-5
SUBSAMPLING = 8  # an encoder frame is 1,280 samples (80 ms)
ATTN_MASK = -10000.0  # NeMo's INF_VAL
LEFT, RIGHT = rn.ATT_CONTEXT
CHUNK = RIGHT + 1  # frames per attention chunk
MEL_CACHE = 9  # mel frames of the previous window the causal subsampling needs
LEAD = 16  # virtual mel frames before the first window (2 subsampled frames)
DROP = 2  # subsampled frames of the mel cache (or lead), dropped
# Window sizes in encoder frames: multiples of CHUNK, at least LEFT (so a window refills
# the attention cache). 7.84, 15.68 and 31.36 s.
WINDOWS = (98, 196, 392)
# Frames of the joint per decoder call (see the module docstring).
DECODER_FRAMES = 8


def mel_frames(window: int) -> int:
    """Mel frames of a window of `window` encoder frames (with the mel cache or lead)."""
    return SUBSAMPLING * window + MEL_CACHE


def audio_samples(window: int) -> int:
    """Audio samples of a window's frontend input: the mel frames' STFT windows and one
    sample before them for the pre-emphasis."""
    return HOP_LENGTH * (mel_frames(window) - 1) + N_FFT + 1


def function_name(window: int) -> str:
    return f"window_{window}"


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
    """One window of NeMo's cache-aware encoder, the prompt fusion and the joint's encoder
    projection: `(mel [1, n_mels, 8 N + 9], lead [1], mel_valid [1], prompt [1, P])` ->
    `enc [1, N, joint_hidden]`, with the caches in and out."""

    def __init__(self, sd: dict[str, torch.Tensor], dims: rn.Dims, window: int | None = None):
        super().__init__(sd, ("encoder.", "joint.enc.", "prompt_kernel."))
        self.dims = dims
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

    def forward(self, mel, lead, mel_valid, prompt, attn_cache, conv_cache):
        d = self.dims
        attn_out, conv_out = [], []
        n = self.window or (mel.shape[2] - MEL_CACHE) // SUBSAMPLING
        x, valid = self.subsample(mel, lead, mel_valid, SUBSAMPLING * n + MEL_CACHE)
        first = (lead > 0).float()  # the first window ignores the caches
        length = LEFT + n
        pos = _positions(length, d.d_model)
        # Keys: LEFT cached frames (window-relative -LEFT..-1), then the window's frames.
        key = torch.arange(length, dtype=torch.float32) - LEFT
        query = torch.arange(n, dtype=torch.float32)
        diff = torch.floor(query / CHUNK)[:, None] - torch.floor(key / CHUNK)[None, :]
        # Masks as floats (coremltools converts no boolean `&`, `|`): chunks within the left
        # context, keys before the valid length, cached keys unless this is the first window.
        allowed = (diff >= 0).float() * (diff <= LEFT // CHUNK).float() * (key[None, :] < valid).float()
        allowed = allowed * torch.clamp((key[None, :] >= 0).float() + (1.0 - first), max=1.0)
        mask = allowed.reshape(1, 1, n, length) > 0.5
        for i in range(d.n_layers):
            x, a, c = self._layer(i, x, pos, mask, first, valid, n, attn_cache[i : i + 1], conv_cache[i : i + 1])
            attn_out.append(a)
            conv_out.append(c)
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

    def _attention(self, name: str, x, pos, mask, first, t: int, cache):
        d = self.dims.d_model
        h = self.dims.n_heads
        dk = d // h
        kv = torch.cat([cache.float() * (1.0 - first), x], dim=1)  # [1, L, d]
        length = LEFT + t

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

    def _conv(self, name: str, x: torch.Tensor, first, valid, t: int, cache):
        y = F.linear(x, self.p(f"{name}.pointwise_conv1.weight")[:, :, 0])
        a, b = y.chunk(2, dim=-1)
        frames = torch.arange(t, dtype=torch.float32)
        y = (a * torch.sigmoid(b)) * (frames < valid).float()[None, :, None]
        y = torch.cat([cache.float() * (1.0 - first), y.transpose(1, 2)], dim=-1)  # [1, d, k - 1 + t]
        new_cache = y[:, :, t:]
        y = F.conv1d(y, self.p(f"{name}.depthwise_conv.weight"), groups=self.dims.d_model).transpose(1, 2)
        y = self._ln(f"{name}.batch_norm", y)  # conv_norm_type: layer_norm
        y = y * torch.sigmoid(y)
        return F.linear(y, self.p(f"{name}.pointwise_conv2.weight")[:, :, 0]), new_cache

    def _layer(self, i: int, x, pos, mask, first, valid, t: int, attn_cache, conv_cache):
        b = f"encoder.layers.{i}"
        x = x + 0.5 * self._ff(f"{b}.feed_forward1", self._ln(f"{b}.norm_feed_forward1", x))
        a, attn_cache = self._attention(
            f"{b}.self_attn", self._ln(f"{b}.norm_self_att", x), pos, mask, first, t, attn_cache
        )
        x = x + a
        c, conv_cache = self._conv(f"{b}.conv", self._ln(f"{b}.norm_conv", x), first, valid, t, conv_cache)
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


# Package name suffix per encoder compression (`package.COMPRESSION`); 6-bit palettes are
# the default (REC-0017).
SUFFIX = {"pal6": "", "int8": "-int8", "fp16": "-fp16"}


def convert_models(nemo, tmp: Path, compression: str = "pal6") -> list[cpkg.Model]:
    """The three models; `compression` applies to the encoder (the decoder step is limited by
    per-call latency, so it stays float16)."""
    sd = {k: v.detach() for k, v in nemo.state_dict().items()}
    dims = rn.dims_of(nemo)
    i32 = np.int32
    frontends, encoders = {}, {}
    frontend = Frontend(sd)
    palettes = cpkg.KMeansPalettes(6)
    for window in WINDOWS:
        name = function_name(window)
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
            tmp / f"frontend_{window}.mlpackage",
        )
        caches = (
            torch.zeros(dims.n_layers, LEFT, dims.d_model),
            torch.zeros(dims.n_layers, dims.d_model, dims.conv_kernel - 1),
        )
        encoders[name] = convert(
            Encoder(sd, dims, window),
            (
                torch.zeros(1, dims.n_mels, frames),
                torch.tensor([LEAD], dtype=torch.int32),
                one,
                torch.zeros(1, dims.num_prompts),
                *caches,
            ),
            [
                ct.TensorType("mel", shape=(1, dims.n_mels, frames)),
                ct.TensorType("lead", shape=(1,), dtype=i32),
                ct.TensorType("mel_valid", shape=(1,), dtype=i32),
                ct.TensorType("prompt", shape=(1, dims.num_prompts)),
                ct.TensorType("attn_cache", shape=caches[0].shape, dtype=np.float16),
                ct.TensorType("conv_cache", shape=caches[1].shape, dtype=np.float16),
            ],
            [
                ct.TensorType("enc", dtype=np.float32),
                ct.TensorType("attn_cache_out", dtype=np.float16),
                ct.TensorType("conv_cache_out", dtype=np.float16),
            ],
            ct.precision.FLOAT16,
            tmp / f"encoder_{window}.mlpackage",
        )
        encoders[name] = cpkg.compress(
            encoders[name], tmp / f"encoder_{window}-{compression}.mlpackage", compression, palettes
        )
    state = (dims.pred_layers, 1, dims.pred_hidden)
    decoder = convert(
        Decoder(sd, dims),
        (
            torch.zeros(DECODER_FRAMES, dims.joint_hidden),
            torch.tensor([dims.vocab_size], dtype=torch.int32),
            torch.zeros(state),
            torch.zeros(state),
        ),
        [
            ct.TensorType("enc", shape=(DECODER_FRAMES, dims.joint_hidden)),
            ct.TensorType("label", shape=(1,), dtype=i32),
            ct.TensorType("h", shape=state),
            ct.TensorType("c", shape=state),
        ],
        [
            ct.TensorType("tokens", dtype=i32),
            ct.TensorType("h_out", dtype=np.float32),
            ct.TensorType("c_out", dtype=np.float32),
        ],
        ct.precision.FLOAT16,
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
        cpkg.Model("decoder", decoder, "ane"),
    ]


# Python twin of the Rust decoder -------------------------------------------------------


class Nemotron(decode.Nemotron):
    """A Nemotron package: the decoding of `decode.nemotron.Nemotron` (windows, the greedy
    RNN-T loop, language tags, segments) with the package's Core ML models."""

    def __init__(self, directory: Path, compute_units: dict[str, str] | None = None):
        super().__init__(directory)
        units = compute_units or {}
        self.frontends = {
            n: cpkg.load(directory, "frontend", function_name(n), units.get("frontend")) for n in self.windows_sizes
        }
        self.encoders = {
            n: cpkg.load(directory, "encoder", function_name(n), units.get("encoder")) for n in self.windows_sizes
        }
        d = self.config["dims"]
        self.caches = (
            np.zeros((d["n_layers"], self.config["attention_context"][0], d["d_model"]), np.float16),
            np.zeros((d["n_layers"], d["d_model"], d["conv_kernel"] - 1), np.float16),
        )
        self.decoder = cpkg.load(directory, "decoder", None, units.get("decoder"))

    def encode_window(self, window: decode.Window, audio: np.ndarray, prompt: np.ndarray) -> np.ndarray:
        n = window.size
        mel = self.frontends[n].predict(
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
            "prompt": prompt[None].astype(np.float32),
            "attn_cache": self.caches[0],
            "conv_cache": self.caches[1],
        }
        out = self.encoders[n].predict(inputs)
        self.caches = (out["attn_cache_out"].astype(np.float16), out["conv_cache_out"].astype(np.float16))
        return np.asarray(out["enc"], np.float32)[0, : window.valid]

    def initial_state(self) -> tuple[np.ndarray, np.ndarray]:
        d = self.config["dims"]
        shape = (d["pred_layers"], 1, d["pred_hidden"])
        return np.zeros(shape, np.float32), np.zeros(shape, np.float32)

    def block(self, frames: np.ndarray, label: int, state):
        h, c = state
        out = self.decoder.predict({"enc": frames, "label": np.array([label], np.int32), "h": h, "c": c})
        tokens = [int(t) for t in out["tokens"].reshape(-1)]
        return tokens, (out["h_out"].astype(np.float32), out["c_out"].astype(np.float32))


class TorchNemotron(decode.Nemotron):
    """The decoding with the float32 PyTorch ports (no package models): checks the ports and
    the window plan against NeMo."""

    def __init__(self, nemo, sd: dict, dims: rn.Dims, config: dict, vocab: list[str]):
        self.config = config
        self._setup(vocab)
        self.frontend = Frontend(sd)
        self.encoder = Encoder(sd, dims)
        self.decoder = Decoder(sd, dims)
        self.caches = (
            torch.zeros(dims.n_layers, LEFT, dims.d_model),
            torch.zeros(dims.n_layers, dims.d_model, dims.conv_kernel - 1),
        )

    def encode_window(self, window: decode.Window, audio: np.ndarray, prompt: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            mel = self.frontend(
                torch.from_numpy(window.audio(audio)),
                torch.tensor([window.end(len(audio))], dtype=torch.int32),
                torch.tensor([window.mel_valid], dtype=torch.int32),
            )
            enc, *caches = self.encoder(
                mel,
                torch.tensor([window.lead], dtype=torch.int32),
                torch.tensor([window.mel_valid], dtype=torch.int32),
                torch.from_numpy(prompt[None].astype(np.float32)),
                *self.caches,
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


# Export ----------------------------------------------------------------------------------


def package_config(nemo) -> dict:
    """`config.json` of a package of `nemo`."""
    dims = rn.dims_of(nemo)
    vocab = rn.pieces(nemo)
    from transcribe_models.reference import parakeet as rp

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
        "attention_context": [LEFT, RIGHT],
        "mel_cache": MEL_CACHE,
        "lead": LEAD,
        "drop": DROP,
        "windows": list(WINDOWS),
        "prompts": rn.prompts(nemo),
        "language_tags": rn.language_tags(vocab),
        "languages": rn.LANGUAGES,
        "punctuation": rp.punctuation(vocab),
    }


def verify(out: Path, nemo, torch_twin: TorchNemotron) -> None:
    """Checks the PyTorch ports against NeMo in float32 (encoder output and tokens of JFK
    and the long-form clip, window by window against NeMo's offline encoding), then the
    package's transcripts against NeMo's by word error rate (float16 on the Neural
    Engine)."""
    from transcribe_models.eval import wer

    cases = [("jfk", refs.reference_audio())]
    long = paths.repo_root() / refs.LONG_AUDIO
    if long.exists():
        cases.append(("long", refs.read_wav(long)))
    prompt = torch_twin.prompt("en")
    for label, audio in cases:
        with torch.inference_mode():
            signal = torch.from_numpy(audio)[None]
            enc_ref, enc_len = nemo.forward(
                input_signal=signal,
                input_signal_length=torch.tensor([len(audio)]),
                prompt_indices=torch.tensor([int(np.argmax(prompt))]),
            )
            enc_ref = nemo.joint.project_encoder(enc_ref.transpose(1, 2))[0].numpy()
        enc = np.concatenate([torch_twin.encode_window(w, audio, prompt) for w in torch_twin.windows(len(audio))])
        assert enc.shape[0] == int(enc_len), (enc.shape, int(enc_len))
        err = float(np.abs(enc - enc_ref).max() / np.abs(enc_ref).max())
        text_ref, tokens_ref, frames_ref = rn.nemo_hypothesis(nemo, audio, "en")
        tokens = torch_twin.tokens(audio, "en")
        same = [t.id for t in tokens] == tokens_ref and [t.frame for t in tokens] == frames_ref
        print(f"  {label}: PyTorch port vs NeMo: encoder max|Δ|/max {err:.1e}, tokens and frames equal: {same}")
        assert err < 1e-3 and same, "the PyTorch port differs from NeMo"

    exported = Nemotron(out)
    normalize = wer.normalizer("en")
    for label, audio in cases:
        text_ref = rn.TAG.sub("", rn.nemo_hypothesis(nemo, audio, "en")[0])
        text = exported.transcribe(audio, language="en").text
        error = wer.errors(normalize(text_ref), normalize(text)).wer
        print(
            f"  {label} coreml: {text[:110]!r}\n  {label} nemo:   {text_ref[:110]!r}\n  {label} WER vs NeMo {error:.1%}"
        )
        assert error <= refs.SANITY_WER, f"{label}: transcript differs from NeMo's by {error:.1%} of words"


def reference_cases(out: Path) -> dict:
    """`reference.json`: transcripts by the Python twin (Core ML, the package's compute
    units): JFK without and with timestamps, in English and detected; the long-form clip
    (several windows) with and without timestamps."""
    exported = Nemotron(out)
    root = paths.repo_root()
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
    return {"cases": results}


def write_references(out: Path) -> None:
    """Rewrites `out/reference.json` from the package's models (no checkpoint needed)."""
    (out / "reference.json").write_text(json.dumps(reference_cases(out), indent=1, ensure_ascii=False) + "\n")


def export(name: str, root: Path, compression: str = "pal6") -> Path:
    """Exports checkpoint `name` (`3.5-asr-0.6b`) to `root/nemotron-<name><suffix>`
    (`SUFFIX` of the encoder's `compression`), verifies it against NeMo and writes
    `reference.json`."""
    package_name = f"nemotron-{name}{SUFFIX[compression]}"
    print(package_name)
    nemo = rn.load(name)
    sd = {k: v.detach() for k, v in nemo.state_dict().items()}
    config = package_config(nemo)
    vocab = rn.pieces(nemo)
    torch_twin = TorchNemotron(nemo, sd, rn.dims_of(nemo), config, vocab)
    out = root / package_name
    start = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        models = convert_models(nemo, tmp, compression)
        vocab_file = rn.vocabulary_file(nemo, tmp / "vocab.sentencepiece")
        license_file = tmp / "LICENSE"
        license_file.write_text(rn.license_text(), encoding="utf-8")
        manifest = cpkg.write(
            out,
            name=package_name,
            architecture="nemotron-rnnt",
            license=rn.LICENSE,
            source=rn.CHECKPOINTS[name],
            config=config,
            vocabulary=("sentencepiece", vocab_file),
            models=models,
            notices=[license_file],
        )
    seconds = round(time.perf_counter() - start, 1)
    verify(out, nemo, torch_twin)
    write_references(out)
    size = cpkg.size(manifest) / 2**20
    print(f"  wrote {out} (Core ML models {size:.0f} MiB; converted in {seconds} s)")
    return out
