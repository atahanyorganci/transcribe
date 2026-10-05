"""Cohere Transcribe: PyTorch ports of the model for coremltools, the export of Cohere
packages, and `Cohere`, the Python twin of the Rust decoder.

The package (`docs/spec/cohere-package.md`) has three models:

* `frontend` (float32, CPU), one function per audio bucket `audio_<samples>`: the
  reference's features (NeMo's `FilterbankFeatures` with per-feature normalization, as
  Parakeet's; the STFT as a convolution), `(audio [n] f32, length [1] i32) -> (mel [1,
  n_mels, n / 160 + 1] f32, mel_length [1] i32)`;
* `encoder` (6-bit palettes), same functions: `(mel, mel_length) -> (cross_k, cross_v
  [dec_layers, frames, dec_model] f16)`: the FastConformer encoder (length-masked), the
  decoder's projection of it, and every decoder layer's cross-attention keys and values;
* `prompt` (Neural Engine), same functions: the decoder over the whole prompt at once,
  `(tokens [1, prompt_tokens] i32, cross_k, cross_v [dec_layers, frames, dec_model] f16,
  cross_mask [1, 1, 1, frames] f16) -> (logits [1, vocab] f16, k, v [dec_layers,
  prompt_tokens, dec_model] f16)`: the last position's logits and the prompt's
  self-attention keys and values, which the host writes into the decoder's caches; one
  call instead of one per prompt token (REC-0029);
* `decoder` (stateful, Neural Engine), one token per call: `(token [1, 1] i32, offset [1] i32,
  cross_mask [1, 1, 1, max_frames] f16) -> logits [1, vocab] f16`, with states `k_cache`,
  `v_cache` `[dec_layers, dec_positions, dec_model]` (self-attention, the token's row
  written in place at `offset`) and `cross_k`, `cross_v` `[dec_layers, max_frames,
  dec_model]` (filled from the encoder once per chunk, frames past the chunk's masked by
  `cross_mask`).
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
from transcribe_models import package as cpkg
from transcribe_models import paths
from transcribe_models import reference as refs
from transcribe_models.decode import cohere as decode
from transcribe_models.parakeet import Frontend as ParakeetFrontend
from transcribe_models.parakeet import Weights, convert
from transcribe_models.reference import cohere as rc

# Version of the Core ML models' signatures (`coreml_version` in config.json).
COREML_VERSION = 2
SAMPLE_RATE = 16_000
N_FFT = 512
HOP_LENGTH = 160
WIN_LENGTH = 400
LN_EPS = 1e-5
SUBSAMPLING = 8
ATTN_MASK = -10000.0
# The reference's chunking (`CohereAsrFeatureExtractor`): clips of at most 35 s, audio over
# 30 s (35 - 5) split at the quietest 1,600-sample stretch of a chunk's last 5 s.
MAX_CLIP = 35 * SAMPLE_RATE
SEARCH = 5 * SAMPLE_RATE
ENERGY_WINDOW = 1_600
# Encoder lengths: 35 s only (REC-0032, as FluidVoice's): each length's four encoder
# segments and prompt function hold their own copy of the weights on the Neural Engine
# (1.5 GiB a length), and 10, 20 and 35 s (4.45 GiB of programs) didn't fit Core ML's
# compile cache, so loads recompiled. Shorter clips are padded to 35 s.
AUDIO_BUCKETS = (MAX_CLIP,)


def mel_frames(samples: int) -> int:
    return samples // HOP_LENGTH + 1


def encoder_frames(samples: int) -> int:
    """Encoder frames of a padded input of `samples`: three stride-2 convolutions (padding 1,
    kernel 3) over its mel frames."""
    frames = mel_frames(samples)
    for _ in range(3):
        frames = (frames - 1) // 2 + 1
    return frames


def function_name(samples: int) -> str:
    return f"audio_{samples}"


# PyTorch ports -------------------------------------------------------------------------


class Frontend(ParakeetFrontend):
    """The reference's features: Parakeet's port with Cohere's window (Hann, 400 samples,
    `periodic=False`) and mel filters (librosa, Slaney)."""

    def __init__(self, filters: np.ndarray):
        window = torch.hann_window(WIN_LENGTH, periodic=False)
        super().__init__(
            {"preprocessor.featurizer.window": window, "preprocessor.featurizer.fb": torch.from_numpy(filters)[None]}
        )


def _stage_length(n: torch.Tensor, stage: int) -> torch.Tensor:
    """Valid frames after `stage` stride-2 convolutions (padding 1, kernel 3) of `n`:
    `ceil(n / 2^stage)`, one expression per stage. The Neural Engine drops all but the first
    of chained `floor((n - 1) / 2) + 1` stages (lesson MODELS-L-0007)."""
    return torch.floor((n + float(2**stage - 1)) / float(2**stage))


def _time_mask(x: torch.Tensor, n: torch.Tensor, axis: int, t: int) -> torch.Tensor:
    shape = [1] * x.dim()
    shape[axis] = t
    return x * (torch.arange(t, dtype=torch.float32) < n).float().reshape(shape)


class Encoder(Weights):
    """transformers' `ParakeetEncoder` (the FastConformer) on one bucket, then the decoder's
    projection and every decoder layer's cross-attention keys and values. Padding is masked
    as the reference masks a padded batch. Sizes are Python constants (`frames`).

    The encoder can be split into segments of layers `[start, end)`: the first takes `(mel
    [1, n_mels, F], mel_length [1])` and subsamples, later ones take `(hidden [1, T, d_model],
    mel_length)`; the last returns `(cross_k, cross_v [dec_layers, T, dec_model])`, the others
    `hidden`. Only the segment's tensors are kept (cast to float32)."""

    def __init__(self, sd: dict[str, torch.Tensor], dims: rc.Dims, frames: int, layers: tuple[int, int] | None = None):
        start, end = layers or (0, dims.n_layers)
        prefixes = tuple(f"model.encoder.layers.{i}." for i in range(start, end))
        if start == 0:
            prefixes += ("model.encoder.subsampling.",)
        if end == dims.n_layers:
            prefixes += ("model.decoder.proj.",) + tuple(
                f"model.decoder.layers.{i}.encoder_attn." for i in range(dims.dec_layers)
            )
        super().__init__(sd, prefixes, clone=False)
        self.dims = dims
        self.frames = frames  # mel frames of the bucket
        self.start, self.end = start, end
        for i in range(start, end):
            b = f"model.encoder.layers.{i}.conv.norm"
            scale = self.p(f"{b}.weight") / torch.sqrt(self.p(f"{b}.running_var") + 1e-5)
            self.register_buffer(f"bn_scale_{i}", scale)
            self.register_buffer(f"bn_shift_{i}", self.p(f"{b}.bias") - self.p(f"{b}.running_mean") * scale)

    @property
    def first(self) -> bool:
        return self.start == 0

    @property
    def last(self) -> bool:
        return self.end == self.dims.n_layers

    def subsampled(self, mel_length: torch.Tensor) -> tuple[int, torch.Tensor]:
        """Encoder frames of the bucket (a constant) and the valid ones."""
        t = self.frames
        for _ in range(3):
            t = (t - 1) // 2 + 1
        return t, _stage_length(mel_length.float(), 3)

    def forward(self, x: torch.Tensor, mel_length: torch.Tensor):
        x = self.encode(x, mel_length)
        if not self.last:
            return x
        h = F.linear(x, self.p("model.decoder.proj.weight"), self.p("model.decoder.proj.bias"))[0]  # [T, dec]
        ks, vs = [], []
        for i in range(self.dims.dec_layers):
            a = f"model.decoder.layers.{i}.encoder_attn"
            ks.append(F.linear(h, self.p(f"{a}.k_proj.weight"), self.p(f"{a}.k_proj.bias")))
            vs.append(F.linear(h, self.p(f"{a}.v_proj.weight"), self.p(f"{a}.v_proj.bias")))
        return torch.stack(ks), torch.stack(vs)

    def encode(self, x: torch.Tensor, mel_length: torch.Tensor) -> torch.Tensor:
        """This segment's layers on `x` (mel for the first segment, else the previous
        segment's output): `[1, T, d_model]`, frames past the valid length undefined."""
        d = self.dims
        t, n = self.subsampled(mel_length)
        if self.first:
            x = self.subsample(x, mel_length)
        pos = _positions(t, d.d_model)
        key = (torch.arange(t, dtype=torch.float32) < n).reshape(1, 1, 1, t)
        for i in range(self.start, self.end):
            x = self._layer(i, x, pos, key, n, t)
        return x

    def subsample(self, mel: torch.Tensor, mel_length: torch.Tensor) -> torch.Tensor:
        d = self.dims
        s = "model.encoder.subsampling.layers"
        mel_n = mel_length.float()
        n = mel_n
        t = self.frames
        x = _time_mask(mel.transpose(1, 2)[:, None], n, 2, t)  # [1, 1, T, F]
        x = F.conv2d(x, self.p(f"{s}.0.weight"), self.p(f"{s}.0.bias"), stride=2, padding=1)
        t, n = (t - 1) // 2 + 1, _stage_length(mel_n, 1)
        x = F.relu(_time_mask(x, n, 2, t))
        for stage, (dw, pw) in enumerate(((2, 3), (5, 6)), start=2):
            weight, bias = self.p(f"{s}.{dw}.weight"), self.p(f"{s}.{dw}.bias")
            x = F.conv2d(x, weight, bias, stride=2, padding=1, groups=d.subsampling_channels)
            t, n = (t - 1) // 2 + 1, _stage_length(mel_n, stage)
            x = _time_mask(x, n, 2, t)
            x = F.relu(_time_mask(F.conv2d(x, self.p(f"{s}.{pw}.weight"), self.p(f"{s}.{pw}.bias")), n, 2, t))
        bins = d.n_mels // SUBSAMPLING
        x = x.transpose(1, 2).reshape(1, t, d.subsampling_channels * bins)
        linear = "model.encoder.subsampling.linear"
        return F.linear(x, self.p(f"{linear}.weight"), self.p(f"{linear}.bias"))

    def _ln(self, name: str, x: torch.Tensor) -> torch.Tensor:
        if not CENTERED_LAYER_NORM:
            return F.layer_norm(x, (self.dims.d_model,), self.p(f"{name}.weight"), self.p(f"{name}.bias"), LN_EPS)
        centered = x - x.mean(dim=-1, keepdim=True)
        variance = (centered * centered).mean(dim=-1, keepdim=True)
        return centered * torch.rsqrt(variance + LN_EPS) * self.p(f"{name}.weight") + self.p(f"{name}.bias")

    def _ff(self, name: str, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(x, self.p(f"{name}.linear1.weight"), self.p(f"{name}.linear1.bias"))
        return F.linear(y * torch.sigmoid(y), self.p(f"{name}.linear2.weight"), self.p(f"{name}.linear2.bias"))

    def _attention(self, name: str, x: torch.Tensor, pos: torch.Tensor, key: torch.Tensor, t: int) -> torch.Tensor:
        d = self.dims.d_model
        h = self.dims.n_heads
        dk = d // h

        def heads(y):
            return y.reshape(1, -1, h, dk).transpose(1, 2)

        def linear(y, proj):
            return F.linear(y, self.p(f"{name}.{proj}.weight"), self.p(f"{name}.{proj}.bias"))

        q, k, v = heads(linear(x, "q_proj")), heads(linear(x, "k_proj")), heads(linear(x, "v_proj"))
        pp = heads(F.linear(pos[None], self.p(f"{name}.relative_k_proj.weight")))  # [1, h, 2t - 1, dk]
        q_u = q + self.p(f"{name}.bias_u")[None, :, None, :]
        q_v = q + self.p(f"{name}.bias_v")[None, :, None, :]
        if SCALED_QUERIES:  # scale before the products: smaller float16 intermediates
            q_u, q_v = q_u * dk**-0.5, q_v * dk**-0.5
        bd = q_v @ pp.transpose(-1, -2)
        bd = F.pad(bd, (1, 0)).reshape(1, h, 2 * t, t)[:, :, 1:].reshape(1, h, t, 2 * t - 1)[..., :t]
        scores = q_u @ k.transpose(-1, -2) + bd
        if not SCALED_QUERIES:
            scores = scores * dk**-0.5
        scores = torch.where(key > 0, scores, torch.full_like(scores, ATTN_MASK))
        out = torch.softmax(scores, dim=-1) @ v
        return linear(out.transpose(1, 2).reshape(1, t, d), "o_proj")

    def _conv(self, i: int, name: str, x: torch.Tensor, n: torch.Tensor, t: int) -> torch.Tensor:
        y = F.linear(x, self.p(f"{name}.pointwise_conv1.weight")[:, :, 0], self.p(f"{name}.pointwise_conv1.bias"))
        a, b = y.chunk(2, dim=-1)
        y = _time_mask(a * torch.sigmoid(b), n, 1, t).transpose(1, 2)  # [1, d, t]
        k = self.dims.conv_kernel
        y = F.conv1d(
            y,
            self.p(f"{name}.depthwise_conv.weight"),
            self.p(f"{name}.depthwise_conv.bias"),
            padding=(k - 1) // 2,
            groups=self.dims.d_model,
        )
        y = y * getattr(self, f"bn_scale_{i}")[None, :, None] + getattr(self, f"bn_shift_{i}")[None, :, None]
        y = (y * torch.sigmoid(y)).transpose(1, 2)
        return F.linear(y, self.p(f"{name}.pointwise_conv2.weight")[:, :, 0], self.p(f"{name}.pointwise_conv2.bias"))

    def _layer(self, i: int, x, pos, key, n, t: int):
        b = f"model.encoder.layers.{i}"
        x = x + 0.5 * self._ff(f"{b}.feed_forward1", self._ln(f"{b}.norm_feed_forward1", x))
        x = x + self._attention(f"{b}.self_attn", self._ln(f"{b}.norm_self_att", x), pos, key, t)
        x = x + self._conv(i, f"{b}.conv", self._ln(f"{b}.norm_conv", x), n, t)
        x = x + 0.5 * self._ff(f"{b}.feed_forward2", self._ln(f"{b}.norm_feed_forward2", x))
        return self._ln(f"{b}.norm_out", x)


def _positions(length: int, d: int) -> torch.Tensor:
    positions = torch.arange(length - 1, -length, -1, dtype=torch.float32)[:, None]
    div = torch.exp(torch.arange(0, d, 2, dtype=torch.float32) * -(math.log(10000.0) / d))
    angles = positions * div
    return torch.stack([torch.sin(angles), torch.cos(angles)], dim=-1).reshape(2 * length - 1, d)


def valid_frames(samples: int) -> int:
    """Encoder frames of `samples` audio (the reference's valid length): three stride-2
    stages over its `samples // 160` valid mel frames."""
    frames = samples // HOP_LENGTH
    for _ in range(3):
        frames = (frames - 1) // 2 + 1
    return frames


def _attention(q, k, v, heads: int, d: int, mask=None):
    """Multi-head attention, written out (MODELS-L-0003): `q` `[1, T, d]`, `k`/`v` `[1, S, d]`."""
    hd = d // heads
    q = q.reshape(1, -1, heads, hd).transpose(1, 2)
    k = k.reshape(1, -1, heads, hd).transpose(1, 2)
    v = v.reshape(1, -1, heads, hd).transpose(1, 2)
    scores = (q @ k.transpose(-1, -2)) * hd**-0.5
    if mask is not None:
        scores = scores + mask
    return (torch.softmax(scores, dim=-1) @ v).transpose(1, 2).reshape(1, -1, d)


class Decoder(Weights):
    """One token of the reference's decoder with the caches as states: `(token [1, 1], offset
    [1], cross_mask [1, 1, 1, max_frames]) -> logits [1, vocab]`."""

    def __init__(self, sd: dict[str, torch.Tensor], dims: rc.Dims, max_frames: int):
        super().__init__(sd, ("model.decoder.", "proj_out."), clone=False)
        self.dims = dims
        layers, positions, d = dims.dec_layers, dims.dec_positions, dims.dec_model
        self.register_buffer("k_cache", torch.zeros(layers, positions, d))
        self.register_buffer("v_cache", torch.zeros(layers, positions, d))
        self.register_buffer("cross_k", torch.zeros(layers, max_frames, d))
        self.register_buffer("cross_v", torch.zeros(layers, max_frames, d))

    def _ln(self, name: str, x):
        return F.layer_norm(x, (self.dims.dec_model,), self.p(f"{name}.weight"), self.p(f"{name}.bias"), LN_EPS)

    def _linear(self, name: str, x):
        return F.linear(x, self.p(f"{name}.weight"), self.p(f"{name}.bias"))

    def forward(self, token: torch.Tensor, offset: torch.Tensor, cross_mask: torch.Tensor) -> torch.Tensor:
        d = self.dims
        positions = d.dec_positions
        x = F.embedding(token, self.p("model.decoder.embed_tokens.weight"))  # [1, 1, D]
        x = x + F.embedding(offset, self.p("model.decoder.pos_emb.weight"))[None]
        x = self._ln("model.decoder.embedding_layernorm", x)
        slots = torch.arange(positions)
        mask = torch.where(slots <= offset, 0.0, ATTN_MASK).reshape(1, 1, 1, positions)
        for i in range(d.dec_layers):
            b = f"model.decoder.layers.{i}"
            h = self._ln(f"{b}.input_layernorm", x)
            q = self._linear(f"{b}.self_attn.q_proj", h)
            k = self._linear(f"{b}.self_attn.k_proj", h)
            v = self._linear(f"{b}.self_attn.v_proj", h)
            self.k_cache[i : i + 1, offset : offset + 1] = k
            self.v_cache[i : i + 1, offset : offset + 1] = v
            a = _attention(q, self.k_cache[i : i + 1], self.v_cache[i : i + 1], d.dec_heads, d.dec_model, mask)
            x = x + self._linear(f"{b}.self_attn.o_proj", a)
            h = self._ln(f"{b}.post_attention_layernorm", x)
            q = self._linear(f"{b}.encoder_attn.q_proj", h)
            a = _attention(q, self.cross_k[i : i + 1], self.cross_v[i : i + 1], d.dec_heads, d.dec_model, cross_mask)
            x = x + self._linear(f"{b}.encoder_attn.o_proj", a)
            h = self._ln(f"{b}.final_layernorm", x)
            x = x + self._linear(f"{b}.mlp.fc2", F.relu(self._linear(f"{b}.mlp.fc1", h)))
        x = self._ln("model.decoder.norm", x)
        return self._linear("proj_out", x)[0]  # [1, vocab]


class Prompt(Weights):
    """The decoder over a prompt of `n` tokens at offsets 0 to `n - 1` in one call, with one
    chunk's cross-attention keys and values as inputs: `(tokens [1, n], cross_k, cross_v
    [dec_layers, frames, dec_model], cross_mask [1, 1, 1, frames]) -> (logits [1, vocab],
    k, v [dec_layers, n, dec_model])`, the last position's logits and every layer's
    self-attention keys and values, as `Decoder` would leave them in its caches."""

    def __init__(self, sd: dict[str, torch.Tensor], dims: rc.Dims, n: int):
        super().__init__(sd, ("model.decoder.", "proj_out."), clone=False)
        self.dims = dims
        causal = torch.triu(torch.full((n, n), ATTN_MASK), diagonal=1)
        self.register_buffer("causal", causal.reshape(1, 1, n, n))
        self.register_buffer("positions", torch.arange(n))

    _ln = Decoder._ln
    _linear = Decoder._linear

    def forward(self, tokens, cross_k, cross_v, cross_mask):
        d = self.dims
        x = F.embedding(tokens, self.p("model.decoder.embed_tokens.weight"))  # [1, n, D]
        x = x + F.embedding(self.positions, self.p("model.decoder.pos_emb.weight"))[None]
        x = self._ln("model.decoder.embedding_layernorm", x)
        ks, vs = [], []
        for i in range(d.dec_layers):
            b = f"model.decoder.layers.{i}"
            h = self._ln(f"{b}.input_layernorm", x)
            q = self._linear(f"{b}.self_attn.q_proj", h)
            k = self._linear(f"{b}.self_attn.k_proj", h)
            v = self._linear(f"{b}.self_attn.v_proj", h)
            ks.append(k)
            vs.append(v)
            a = _attention(q, k, v, d.dec_heads, d.dec_model, self.causal)
            x = x + self._linear(f"{b}.self_attn.o_proj", a)
            h = self._ln(f"{b}.post_attention_layernorm", x)
            q = self._linear(f"{b}.encoder_attn.q_proj", h)
            a = _attention(q, cross_k[i : i + 1], cross_v[i : i + 1], d.dec_heads, d.dec_model, cross_mask)
            x = x + self._linear(f"{b}.encoder_attn.o_proj", a)
            h = self._ln(f"{b}.final_layernorm", x)
            x = x + self._linear(f"{b}.mlp.fc2", F.relu(self._linear(f"{b}.mlp.fc1", h)))
        x = self._ln("model.decoder.norm", x[:, -1:])
        return self._linear("proj_out", x)[0], torch.cat(ks), torch.cat(vs)


# Conversion ----------------------------------------------------------------------------

# Layer norms written out (centered before the variance) in the encoder (experiment).
CENTERED_LAYER_NORM = False
# Queries scaled before the attention products (experiment).
SCALED_QUERIES = False
# Encoder segments (layers per model): one 48-layer model runs slower on the Neural Engine
# than four of 12 (652 against 4 x 91 ms per 35 s window, Apple M4), and each segment
# compiles on its own.
SEGMENT_LAYERS = 12
# Package name suffix per weight compression (`package.COMPRESSION`); 6-bit palettes are the
# default (REC-0017).
SUFFIX = {"pal6": "", "int8": "-int8", "fp16": "-fp16"}


def segments(dims: rc.Dims) -> list[tuple[int, int]]:
    return [(a, min(a + SEGMENT_LAYERS, dims.n_layers)) for a in range(0, dims.n_layers, SEGMENT_LAYERS)]


def convert_models(
    sd: dict, dims: rc.Dims, filters: np.ndarray, tmp: Path, prompt_tokens: int, compression: str = "pal6"
):
    """The models: the front end, the encoder segments `encoder_<k>`, the prompt block for
    prompts of `prompt_tokens` and the decoder; `compression` applies to the encoder, the
    prompt and the decoder."""
    i32 = np.int32
    palettes = cpkg.KMeansPalettes(6)
    names = [function_name(n) for n in AUDIO_BUCKETS]
    frontend = Frontend(filters)
    frontends = {}
    for samples in AUDIO_BUCKETS:
        frontends[function_name(samples)] = convert(
            frontend,
            (torch.zeros(samples), torch.tensor([samples], dtype=torch.int32)),
            [ct.TensorType("audio", shape=(samples,)), ct.TensorType("length", shape=(1,), dtype=i32)],
            [ct.TensorType("mel"), ct.TensorType("mel_length", dtype=i32)],
            ct.precision.FLOAT32,
            tmp / f"frontend_{samples}.mlpackage",
        )
    models = [cpkg.Model("frontend", cpkg.save_multifunction(frontends, tmp / "frontend.mlpackage"), "cpu", names)]
    description = cpkg.COMPRESSION[compression]
    for k, layers in enumerate(segments(dims)):
        functions = {}
        for samples in AUDIO_BUCKETS:
            frames, t = mel_frames(samples), encoder_frames(samples)
            encoder = Encoder(sd, dims, frames, layers)
            if encoder.first:
                example = torch.zeros(1, dims.n_mels, frames)
                first = ct.TensorType("mel", shape=(1, dims.n_mels, frames))
            else:
                example = torch.zeros(1, t, dims.d_model)
                first = ct.TensorType("hidden", shape=(1, t, dims.d_model), dtype=np.float16)
            if encoder.last:
                outputs = [ct.TensorType("cross_k", dtype=np.float16), ct.TensorType("cross_v", dtype=np.float16)]
            else:
                outputs = [ct.TensorType("hidden_out", dtype=np.float16)]
            path = convert(
                encoder,
                (example, torch.tensor([frames - 1], dtype=torch.int32)),
                [first, ct.TensorType("mel_length", shape=(1,), dtype=i32)],
                outputs,
                ct.precision.FLOAT16,
                tmp / f"encoder_{k}_{samples}.mlpackage",
            )
            functions[function_name(samples)] = cpkg.compress(
                path, tmp / f"encoder_{k}_{samples}-{compression}.mlpackage", compression, palettes
            )
            del encoder
        multi = cpkg.save_multifunction(functions, tmp / f"encoder_{k}.mlpackage")
        models.append(cpkg.Model(f"encoder_{k}", multi, "ane", names, description))
    prompts = {}
    for samples in AUDIO_BUCKETS:
        t = encoder_frames(samples)
        cross = (dims.dec_layers, t, dims.dec_model)
        path = convert(
            Prompt(sd, dims, prompt_tokens),
            (
                torch.zeros(1, prompt_tokens, dtype=torch.int32),
                torch.zeros(cross),
                torch.zeros(cross),
                torch.zeros(1, 1, 1, t),
            ),
            [
                ct.TensorType("tokens", shape=(1, prompt_tokens), dtype=i32),
                ct.TensorType("cross_k", shape=cross, dtype=np.float16),
                ct.TensorType("cross_v", shape=cross, dtype=np.float16),
                ct.TensorType("cross_mask", shape=(1, 1, 1, t), dtype=np.float16),
            ],
            [
                ct.TensorType("logits", dtype=np.float16),
                ct.TensorType("k", dtype=np.float16),
                ct.TensorType("v", dtype=np.float16),
            ],
            ct.precision.FLOAT16,
            tmp / f"prompt_{samples}.mlpackage",
        )
        prompts[function_name(samples)] = cpkg.compress(
            path, tmp / f"prompt_{samples}-{compression}.mlpackage", compression, palettes
        )
    multi = cpkg.save_multifunction(prompts, tmp / "prompt.mlpackage")
    models.append(cpkg.Model("prompt", multi, "ane", names, description))
    max_frames = encoder_frames(MAX_CLIP)
    i32t = torch.int32
    example = (torch.zeros(1, 1, dtype=i32t), torch.zeros(1, dtype=i32t), torch.zeros(1, 1, 1, max_frames))
    with torch.inference_mode():
        traced = torch.jit.trace(Decoder(sd, dims, max_frames).eval(), example, check_trace=False)  # states
    cache = (dims.dec_layers, dims.dec_positions, dims.dec_model)
    cross = (dims.dec_layers, max_frames, dims.dec_model)

    def state(name, shape):
        return ct.StateType(wrapped_type=ct.TensorType(shape=shape, dtype=np.float16), name=name)

    decoder = ct.convert(
        traced,
        inputs=[
            ct.TensorType("token", shape=(1, 1), dtype=i32),
            ct.TensorType("offset", shape=(1,), dtype=i32),
            ct.TensorType("cross_mask", shape=(1, 1, 1, max_frames), dtype=np.float16),
        ],
        outputs=[ct.TensorType("logits", dtype=np.float16)],
        states=[state("k_cache", cache), state("v_cache", cache), state("cross_k", cross), state("cross_v", cross)],
        minimum_deployment_target=cpkg.TARGET,
        compute_precision=ct.precision.FLOAT16,
        skip_model_load=True,
    )
    decoder.save(str(tmp / "decoder.mlpackage"))
    decoder = cpkg.compress(tmp / "decoder.mlpackage", tmp / f"decoder-{compression}.mlpackage", compression, palettes)
    models.append(cpkg.Model("decoder", decoder, "ane", compression=description))
    return models


# Python twin of the Rust decoder -------------------------------------------------------


class Cohere(decode.Cohere):
    """A Cohere package: the decoding of `decode.cohere.Cohere` with the package's Core ML
    models. `encode` runs the front end and the encoder segments and writes the chunk's
    cross-attention keys and values into the decoder's state."""

    def __init__(self, directory: Path, compute_units: dict[str, str] | None = None):
        super().__init__(directory)
        units = compute_units or {}
        self.frontends = {
            n: cpkg.load(directory, "frontend", function_name(n), units.get("frontend")) for n in self.buckets
        }
        self.encoders = {
            n: [
                cpkg.load(directory, f"encoder_{k}", function_name(n), units.get(f"encoder_{k}", units.get("encoder")))
                for k in range(self.config["encoder_segments"])
            ]
            for n in self.buckets
        }
        self.decoder = cpkg.load(directory, "decoder", None, units.get("decoder"))
        # Version 2 packages decode the prompt in one call.
        self.prompts = {}
        if "prompt" in manifests.read(directory)["models"]:
            self.prompts = {
                n: cpkg.load(directory, "prompt", function_name(n), units.get("prompt")) for n in self.buckets
            }
        self.state = self.decoder.make_state()
        self.cross_mask = None
        self.chunk = None

    def encode(self, samples: np.ndarray) -> None:
        n = next(b for b in self.buckets if b >= len(samples))
        padded = np.zeros(n, np.float32)
        padded[: len(samples)] = samples
        features = self.frontends[n].predict({"audio": padded, "length": np.array([len(samples)], np.int32)})
        x = {"mel": features["mel"], "mel_length": features["mel_length"]}
        for segment in self.encoders[n]:
            out = segment.predict(x)
            if "hidden_out" in out:
                x = {"hidden": out["hidden_out"], "mel_length": features["mel_length"]}
        d = self.config["dims"]
        max_frames = self.config["max_frames"]
        frames = out["cross_k"].shape[1]
        for name in ("cross_k", "cross_v"):
            full = np.zeros((d["dec_layers"], max_frames, d["dec_model"]), np.float32)
            full[:, :frames] = out[name]
            self.state.write_state(name, full)
        mask = np.full((1, 1, 1, max_frames), ATTN_MASK, np.float32)
        mask[..., : valid_frames(len(samples))] = 0.0
        self.cross_mask = mask.astype(np.float16)
        self.chunk = (n, out["cross_k"], out["cross_v"], self.cross_mask[..., :frames])

    def prompt_logits(self, prompt: list[int]) -> np.ndarray | None:
        if not self.prompts or len(prompt) != self.config["prompt_tokens"]:
            return None
        n, cross_k, cross_v, mask = self.chunk
        out = self.prompts[n].predict(
            {"tokens": np.array([prompt], np.int32), "cross_k": cross_k, "cross_v": cross_v, "cross_mask": mask}
        )
        d = self.config["dims"]
        for name, rows in (("k_cache", out["k"]), ("v_cache", out["v"])):
            full = np.zeros((d["dec_layers"], d["dec_positions"], d["dec_model"]), np.float32)
            full[:, : len(prompt)] = rows
            self.state.write_state(name, full)
        return np.array(out["logits"], dtype=np.float32, copy=True).reshape(-1)

    def step(self, token: int, offset: int) -> np.ndarray:
        out = self.decoder.predict(
            {
                "token": np.array([[token]], np.int32),
                "offset": np.array([offset], np.int32),
                "cross_mask": self.cross_mask,
            },
            state=self.state,
        )
        return np.array(out["logits"], dtype=np.float32, copy=True).reshape(-1)


class TorchCohere(decode.Cohere):
    """The decoding with the float32 PyTorch ports: checks them against the reference."""

    def __init__(self, sd: dict, dims: rc.Dims, filters: np.ndarray, config: dict, pieces: list[str]):
        self.config = config
        self._setup(pieces)
        self.sd, self.dims = sd, dims
        self.frontend = Frontend(filters)
        self.encoders = {n: Encoder(sd, dims, mel_frames(n)) for n in self.buckets}
        self.decoder = Decoder(sd, dims, encoder_frames(MAX_CLIP)).eval()

    def encode(self, samples: np.ndarray) -> None:
        n = next(b for b in self.buckets if b >= len(samples))
        padded = torch.zeros(n)
        padded[: len(samples)] = torch.from_numpy(samples)
        with torch.inference_mode():
            mel, mel_length = self.frontend(padded, torch.tensor([len(samples)], dtype=torch.int32))
            k, v = self.encoders[n](mel, mel_length)
            self.decoder.cross_k.zero_()
            self.decoder.cross_v.zero_()
            self.decoder.cross_k[:, : k.shape[1]] = k
            self.decoder.cross_v[:, : v.shape[1]] = v
        mask = torch.full((1, 1, 1, self.decoder.cross_k.shape[1]), ATTN_MASK)
        mask[..., : valid_frames(len(samples))] = 0.0
        self.cross_mask = mask

    def step(self, token: int, offset: int) -> np.ndarray:
        with torch.inference_mode():
            logits = self.decoder(
                torch.tensor([[token]], dtype=torch.int32), torch.tensor([offset], dtype=torch.int32), self.cross_mask
            )
        return logits.numpy().reshape(-1)


# Export ----------------------------------------------------------------------------------


def prompt_tokens(prompts: dict[str, list[int]]) -> int:
    """The length every prompt has (the `prompt` model's input)."""
    lengths = {len(prompt) for prompt in prompts.values()}
    if len(lengths) != 1:
        raise ValueError(f"prompts of several lengths {sorted(lengths)}: the prompt model takes one")
    return lengths.pop()


def package_config(processor, dims: rc.Dims) -> dict:
    """`config.json` of a package."""
    tokenizer = processor.tokenizer
    return {
        "sample_rate": SAMPLE_RATE,
        "hop_length": HOP_LENGTH,
        "subsampling": SUBSAMPLING,
        "coreml_version": COREML_VERSION,
        "dims": dataclasses.asdict(dims),
        "audio_buckets": list(AUDIO_BUCKETS),
        "max_frames": encoder_frames(MAX_CLIP),
        "encoder_segments": len(segments(dims)),
        "max_clip": MAX_CLIP,
        "search": SEARCH,
        "energy_window": ENERGY_WINDOW,
        "eos": int(tokenizer.eos_token_id),
        "special_tokens": sorted(int(i) for i in tokenizer.all_special_ids),
        "prompts": rc.prompts(processor),
        # Every language's prompt has this many tokens; the `prompt` model takes them at once.
        "prompt_tokens": prompt_tokens(rc.prompts(processor)),
        "languages": rc.LANGUAGES,
        "default_language": rc.DEFAULT_LANGUAGE,
        "no_space_languages": rc.NO_SPACE_LANGUAGES,
    }


def _reference_check(queue, cases: list[tuple[str, str]], config: dict) -> None:
    """In a child process (the float32 reference and Core ML don't share one well): the
    ports against the reference on JFK (features, encoder output, cross keys, greedy
    tokens), then the reference's transcripts of `cases`."""
    processor, model = rc.load()
    sd = {k: v.detach() for k, v in model.state_dict().items()}
    dims = rc.dims_of(model)
    audio = refs.reference_audio()
    inputs = processor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt", language="en")
    twin = TorchCohere(sd, dims, rc.mel_filters(processor), config, rc.pieces(processor))
    with torch.inference_mode():
        bucket = next(b for b in AUDIO_BUCKETS if b >= len(audio))
        padded = torch.zeros(bucket)
        padded[: len(audio)] = torch.from_numpy(audio)
        mel, mel_length = twin.frontend(padded, torch.tensor([len(audio)], dtype=torch.int32))
        valid = int(mel_length)
        ref_mel = inputs["input_features"][0, :valid].T
        mel_err = float((mel[0, :, :valid] - ref_mel).abs().max())
        out = model.model.encoder(inputs["input_features"], attention_mask=inputs["attention_mask"])
        frames = valid_frames(len(audio))
        ref = out.last_hidden_state[0, :frames]
        enc = twin.encoders[bucket].encode(mel, mel_length)[0, :frames]
        enc_err = float((enc - ref).abs().max() / ref.abs().max())
        cross_k = twin.encoders[bucket](mel, mel_length)[0][:, :frames].numpy()
    _, ref_tokens = rc.generate(processor, model, audio)
    tokens = twin.decode_chunk(audio, twin.prompt("en"))
    results = {
        "mel_err": mel_err,
        "enc_err": enc_err,
        "cross_k": cross_k,
        "tokens_equal": tokens == ref_tokens[0],
        "texts": {},
    }
    for label, path in cases:
        results["texts"][label] = rc.generate(processor, model, refs.read_wav(paths.repo_root() / path))[0]
    queue.put(results)


def verify(out: Path, config: dict) -> None:
    """Checks the PyTorch ports against the reference in float32 (in a child process), then
    the package's transcripts of JFK and the long-form clip against the reference's by word
    error rate (float16 on the Neural Engine)."""
    import multiprocessing

    from transcribe_models.eval import wer

    cases = [("jfk", refs.REFERENCE_AUDIO)]
    if (paths.repo_root() / refs.LONG_AUDIO).exists():
        cases.append(("long", refs.LONG_AUDIO))
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    child = context.Process(target=_reference_check, args=(queue, cases, config))
    child.start()
    results = queue.get()
    child.join()
    print(
        f"  PyTorch ports vs transformers: features max|Δ| {results['mel_err']:.1e}, encoder max|Δ|/max "
        f"{results['enc_err']:.1e}, JFK tokens equal: {results['tokens_equal']}"
    )
    assert results["mel_err"] < 2e-3 and results["enc_err"] < 1e-3 and results["tokens_equal"], "ports differ"
    exported = Cohere(out)
    # The Core ML encoder's cross keys against the port's, frame by frame: a length mask the
    # Neural Engine gets wrong shows at the last frames (lesson MODELS-L-0007).
    audio = refs.reference_audio()
    exported.encode(audio)
    reference = results["cross_k"]
    frames = reference.shape[1]
    got = exported.state.read_state("cross_k")[:, :frames]
    mean = float(np.abs(got - reference).mean() / np.abs(reference).mean())
    last = float(np.abs(got[:, -1] - reference[:, -1]).max() / np.abs(reference).max())
    print(f"  Core ML encoder vs port: cross keys mean|Δ|/mean {mean:.3f}, last frame max|Δ|/max {last:.3f}")
    # 6-bit weights and float16 give about 0.07 on average; a wrong mask breaks the last frame.
    assert mean < 0.15 and last < 0.25, "the Core ML encoder differs from the port"
    normalize = wer.normalizer("en")
    for label, path in cases:
        text = exported.transcribe(refs.read_wav(paths.repo_root() / path)).text
        text_ref = results["texts"][label]
        error = wer.errors(normalize(text_ref), normalize(text)).wer
        print(
            f"  {label} coreml: {text[:110]!r}\n  {label} ref:    {text_ref.strip()[:110]!r}\n  {label} WER {error:.1%}"
        )
        assert error <= refs.SANITY_WER, f"{label}: transcript differs from the reference's by {error:.1%} of words"


def reference_cases(out: Path) -> dict:
    """`reference.json`: transcripts by the Python twin (Core ML, the package's compute
    units): JFK in English and with the default language; the long-form clip (two
    chunks)."""
    exported = Cohere(out)
    root = paths.repo_root()
    cases = [(refs.REFERENCE_AUDIO, "en"), (refs.REFERENCE_AUDIO, None)]
    if (root / refs.LONG_AUDIO).exists():
        cases.append((refs.LONG_AUDIO, "en"))
    results = []
    for audio_path, language in cases:
        transcript = exported.transcribe(refs.read_wav(root / audio_path), language=language)
        results.append(
            {
                "device": "coreml",
                "audio": audio_path,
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


# License terms of the weights: Apache-2.0, a copy of the license and the changes (`NOTICE`).
TERMS = cpkg.Terms(license=rc.LICENSE, text="Apache-2.0.txt", attribution=rc.ATTRIBUTION)


def export(name: str, root: Path, compression: str = "pal6") -> Path:
    """Exports `name` (`transcribe-03-2026`) to `root/cohere-<name><suffix>`, verifies it
    against transformers and writes `reference.json`. Converts from the bfloat16 checkpoint
    (the float32 reference runs in a child process during verification)."""
    from transformers import AutoProcessor, CohereAsrForConditionalGeneration

    package_name = f"cohere-{name}{SUFFIX[compression]}"
    print(package_name)
    processor = AutoProcessor.from_pretrained(rc.REPO)
    model = CohereAsrForConditionalGeneration.from_pretrained(rc.REPO, dtype=torch.bfloat16).eval()
    sd = {k: v.detach() for k, v in model.state_dict().items()}
    dims = rc.dims_of(model)
    del model
    config = package_config(processor, dims)
    out = root / package_name
    start = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        models = convert_models(sd, dims, rc.mel_filters(processor), tmp, config["prompt_tokens"], compression)
        del sd
        vocab = rc.vocabulary_file(processor, tmp / "vocab.sentencepiece")
        manifest = cpkg.write(
            out,
            name=package_name,
            architecture="cohere-asr",
            terms=TERMS,
            source=rc.SOURCE,
            config=config,
            vocabulary=("sentencepiece", vocab),
            models=models,
        )
    seconds = round(time.perf_counter() - start, 1)
    verify(out, config)
    write_references(out)
    size = cpkg.size(manifest) / 2**20
    print(f"  wrote {out} (Core ML models {size:.0f} MiB; converted in {seconds} s)")
    return out
