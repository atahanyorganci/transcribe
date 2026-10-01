"""OpenAI Whisper in MLX as two static-shape graphs, for export to `.mlxfn`.

Both graphs take every weight as a keyword argument (`**weights`, named as in the OpenAI
state dict plus `frontend.mel_filters`), so exported graphs hold no tensors.

* `encoder(audio)`: 30 s of 16 kHz mono audio `[480000]` -> per-decoder-layer
  cross-attention keys/values `[n_text_layer, 1, n_audio_ctx, n_text_state]`. Includes the
  log-mel front end (reflect-padded STFT, mel filter bank, Whisper's normalization), so
  callers only pass PCM samples.
* `decoder(tokens, offset, self_k, self_v, cross_k, cross_v)`: one token `[1, 1]` (int32) at
  position `offset` `[1]` with a preallocated `n_text_ctx`-slot self-attention cache. The
  cache is updated with a positional `where` and attention is masked additively, so no shape
  depends on the decoding step. Returns logits `[1, 1, n_vocab]` and the updated cache.

Weights come from the OpenAI checkpoints (`whisper.load_model`) in float32.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
import mlx.core as mx
import numpy as np
import whisper

SAMPLE_RATE = 16_000
N_FFT = 400
HOP_LENGTH = 160
CHUNK_SAMPLES = 30 * SAMPLE_RATE
LN_EPS = 1e-5


@dataclass
class Model:
    name: str
    dims: whisper.model.ModelDimensions
    # Every tensor: checkpoint parameters (conv kernels in MLX layout) and
    # `frontend.mel_filters` [n_mels, N_FFT // 2 + 1].
    weights: dict[str, mx.array]
    window: mx.array  # periodic Hann, [N_FFT]; a small graph constant

    def encoder_fn(self):
        """`fn(audio, **weights) -> (cross_k, cross_v)`."""

        def fn(audio, **weights):
            return encoder(self, weights, audio)

        return fn

    def decoder_fn(self):
        """`fn(tokens, offset, self_k, self_v, cross_k, cross_v, **weights) -> (logits, self_k, self_v)`."""
        positions = mx.arange(self.dims.n_text_ctx, dtype=mx.int32)

        def fn(*args, **weights):
            return decoder(self, weights, positions, *args)

        return fn


def load(name: str) -> tuple[whisper.Whisper, Model]:
    """Loads an OpenAI checkpoint; returns the PyTorch model (reference) and MLX weights."""
    reference = whisper.load_model(name, device="cpu").float().eval()
    params = {}
    for key, value in reference.state_dict().items():
        array = value.detach().numpy()
        if key.endswith(("conv1.weight", "conv2.weight")):
            array = np.ascontiguousarray(array.transpose(0, 2, 1))  # [out, in, k] -> [out, k, in]
        params[key] = mx.array(array)
    params["encoder.positional_embedding"] = mx.array(reference.encoder.positional_embedding.numpy())
    assets = os.path.join(os.path.dirname(whisper.__file__), "assets", "mel_filters.npz")
    params["frontend.mel_filters"] = mx.array(np.load(assets)[f"mel_{reference.dims.n_mels}"])
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)
    model = Model(name, reference.dims, params, mx.array(window, dtype=mx.float32))
    mx.eval(model.weights)
    return reference, model


def log_mel(m: Model, p: dict, audio: mx.array) -> mx.array:
    """`whisper.log_mel_spectrogram` for one 30 s window: `[480000]` -> `[1, 3000, n_mels]`."""
    pad = N_FFT // 2
    x = mx.concatenate([audio[1 : pad + 1][::-1], audio, audio[-pad - 1 : -1][::-1]])
    n_frames = 1 + (x.shape[0] - N_FFT) // HOP_LENGTH
    frames = mx.as_strided(x, shape=(n_frames, N_FFT), strides=(HOP_LENGTH, 1))
    power = mx.abs(mx.fft.rfft(frames * m.window)[:-1]) ** 2
    mel = power @ p["frontend.mel_filters"].T
    log = mx.log10(mx.maximum(mel, 1e-10))
    log = mx.maximum(log, log.max() - 8.0)
    return ((log + 4.0) / 4.0)[None]


def _linear(p: dict, prefix: str, x: mx.array) -> mx.array:
    y = x @ p[f"{prefix}.weight"].T
    bias = p.get(f"{prefix}.bias")
    return y if bias is None else y + bias


def _ln(p: dict, prefix: str, x: mx.array) -> mx.array:
    return mx.fast.layer_norm(x, p[f"{prefix}.weight"], p[f"{prefix}.bias"], LN_EPS)


def _gelu(x: mx.array) -> mx.array:
    return 0.5 * x * (1.0 + mx.erf(x / math.sqrt(2.0)))


def _attention(q, k, v, n_head: int, mask=None) -> mx.array:
    b, tq, d = q.shape
    tk = k.shape[1]
    hd = d // n_head
    q = q.reshape(b, tq, n_head, hd).transpose(0, 2, 1, 3)
    k = k.reshape(b, tk, n_head, hd).transpose(0, 2, 1, 3)
    v = v.reshape(b, tk, n_head, hd).transpose(0, 2, 1, 3)
    o = mx.fast.scaled_dot_product_attention(q, k, v, scale=hd**-0.5, mask=mask)
    return o.transpose(0, 2, 1, 3).reshape(b, tq, d)


def encoder(m: Model, p: dict, audio: mx.array) -> tuple[mx.array, mx.array]:
    d = m.dims
    x = log_mel(m, p, audio)  # [1, 3000, n_mels], channels last
    x = _gelu(mx.conv1d(x, p["encoder.conv1.weight"], padding=1) + p["encoder.conv1.bias"])
    x = _gelu(mx.conv1d(x, p["encoder.conv2.weight"], stride=2, padding=1) + p["encoder.conv2.bias"])
    x = x + p["encoder.positional_embedding"]
    for i in range(d.n_audio_layer):
        b = f"encoder.blocks.{i}"
        h = _ln(p, f"{b}.attn_ln", x)
        a = _attention(
            _linear(p, f"{b}.attn.query", h),
            _linear(p, f"{b}.attn.key", h),
            _linear(p, f"{b}.attn.value", h),
            d.n_audio_head,
        )
        x = x + _linear(p, f"{b}.attn.out", a)
        h = _ln(p, f"{b}.mlp_ln", x)
        x = x + _linear(p, f"{b}.mlp.2", _gelu(_linear(p, f"{b}.mlp.0", h)))
    x = _ln(p, "encoder.ln_post", x)
    layers = range(d.n_text_layer)
    cross_k = mx.stack([_linear(p, f"decoder.blocks.{i}.cross_attn.key", x) for i in layers])
    cross_v = mx.stack([_linear(p, f"decoder.blocks.{i}.cross_attn.value", x) for i in layers])
    return cross_k, cross_v


def decoder(m: Model, p: dict, positions, tokens, offset, self_k, self_v, cross_k, cross_v):
    d = m.dims
    emb = p["decoder.token_embedding.weight"]
    x = emb[tokens] + p["decoder.positional_embedding"][offset]
    write = (positions == offset).reshape(1, d.n_text_ctx, 1)
    mask = mx.where(positions <= offset, 0.0, -mx.inf).reshape(1, 1, 1, d.n_text_ctx)
    new_k, new_v = [], []
    for i in range(d.n_text_layer):
        b = f"decoder.blocks.{i}"
        h = _ln(p, f"{b}.attn_ln", x)
        k = mx.where(write, _linear(p, f"{b}.attn.key", h), self_k[i])
        v = mx.where(write, _linear(p, f"{b}.attn.value", h), self_v[i])
        new_k.append(k)
        new_v.append(v)
        x = x + _linear(p, f"{b}.attn.out", _attention(_linear(p, f"{b}.attn.query", h), k, v, d.n_text_head, mask))
        h = _ln(p, f"{b}.cross_attn_ln", x)
        a = _attention(_linear(p, f"{b}.cross_attn.query", h), cross_k[i], cross_v[i], d.n_text_head)
        x = x + _linear(p, f"{b}.cross_attn.out", a)
        h = _ln(p, f"{b}.mlp_ln", x)
        x = x + _linear(p, f"{b}.mlp.2", _gelu(_linear(p, f"{b}.mlp.0", h)))
    logits = _ln(p, "decoder.ln", x) @ emb.T
    return logits, mx.stack(new_k), mx.stack(new_v)


def example_inputs(m: Model) -> tuple[tuple, tuple]:
    d = m.dims
    audio = mx.zeros((CHUNK_SAMPLES,))
    cache = mx.zeros((d.n_text_layer, 1, d.n_text_ctx, d.n_text_state))
    cross = mx.zeros((d.n_text_layer, 1, d.n_audio_ctx, d.n_text_state))
    tokens = mx.array([[0]], dtype=mx.int32)
    offset = mx.array([0], dtype=mx.int32)
    return (audio,), (tokens, offset, cache, cache, cross, cross)
