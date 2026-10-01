"""MLX implementation of the static Whisper graphs in `whisper_static.py`.

Same weights (the OpenAI checkpoint, f32) and the same arithmetic, written with MLX's
fused kernels (`mx.fast.scaled_dot_product_attention`, `mx.fast.layer_norm`). Convolutions
use MLX's channels-last layout, so the mel input is transposed inside the encoder.
"""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np

import whisper_static as ws

LN_EPS = 1e-5


def load_params(name: str = "tiny.en") -> tuple[dict[str, mx.array], ws.whisper.model.ModelDimensions]:
    """OpenAI checkpoint → MLX arrays on the current default device."""
    model = ws.load(name)
    params: dict[str, mx.array] = {}
    for key, value in model.state_dict().items():
        array = value.detach().float().numpy()
        if key.endswith(("conv1.weight", "conv2.weight")):
            array = np.ascontiguousarray(array.transpose(0, 2, 1))  # [out, in, k] -> [out, k, in]
        params[key] = mx.array(array)
    params["encoder.positional_embedding"] = mx.array(
        model.encoder.positional_embedding.numpy()
    )
    mx.eval(params)
    return params, model.dims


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


def encoder(p: dict, dims, mel: mx.array) -> tuple[mx.array, mx.array]:
    """mel `[B, n_mels, 3000]` -> cross K/V `[L, B, 1500, D]`."""
    x = mel.transpose(0, 2, 1)
    x = _gelu(mx.conv1d(x, p["encoder.conv1.weight"], padding=1) + p["encoder.conv1.bias"])
    x = _gelu(mx.conv1d(x, p["encoder.conv2.weight"], stride=2, padding=1) + p["encoder.conv2.bias"])
    x = x + p["encoder.positional_embedding"]
    for i in range(dims.n_audio_layer):
        b = f"encoder.blocks.{i}"
        h = _ln(p, f"{b}.attn_ln", x)
        a = _attention(
            _linear(p, f"{b}.attn.query", h),
            _linear(p, f"{b}.attn.key", h),
            _linear(p, f"{b}.attn.value", h),
            dims.n_audio_head,
        )
        x = x + _linear(p, f"{b}.attn.out", a)
        h = _ln(p, f"{b}.mlp_ln", x)
        x = x + _linear(p, f"{b}.mlp.2", _gelu(_linear(p, f"{b}.mlp.0", h)))
    x = _ln(p, "encoder.ln_post", x)
    blocks = range(dims.n_text_layer)
    cross_k = mx.stack([_linear(p, f"decoder.blocks.{i}.cross_attn.key", x) for i in blocks])
    cross_v = mx.stack([_linear(p, f"decoder.blocks.{i}.cross_attn.value", x) for i in blocks])
    return cross_k, cross_v


def decoder_step(p: dict, dims, positions, tokens, offset, self_k, self_v, cross_k, cross_v):
    """One token `[B, 1]` at `offset` `[1]`; returns logits and the updated caches."""
    emb = p["decoder.token_embedding.weight"]
    x = emb[tokens] + p["decoder.positional_embedding"][offset]
    write = (positions == offset).reshape(1, dims.n_text_ctx, 1)
    mask = mx.where(positions <= offset, 0.0, -mx.inf).reshape(1, 1, 1, dims.n_text_ctx)
    new_k, new_v = [], []
    for i in range(dims.n_text_layer):
        b = f"decoder.blocks.{i}"
        h = _ln(p, f"{b}.attn_ln", x)
        k = mx.where(write, _linear(p, f"{b}.attn.key", h), self_k[i])
        v = mx.where(write, _linear(p, f"{b}.attn.value", h), self_v[i])
        new_k.append(k)
        new_v.append(v)
        a = _attention(_linear(p, f"{b}.attn.query", h), k, v, dims.n_text_head, mask)
        x = x + _linear(p, f"{b}.attn.out", a)
        h = _ln(p, f"{b}.cross_attn_ln", x)
        a = _attention(_linear(p, f"{b}.cross_attn.query", h), cross_k[i], cross_v[i], dims.n_text_head)
        x = x + _linear(p, f"{b}.cross_attn.out", a)
        h = _ln(p, f"{b}.mlp_ln", x)
        x = x + _linear(p, f"{b}.mlp.2", _gelu(_linear(p, f"{b}.mlp.0", h)))
    x = _ln(p, "decoder.ln", x)
    logits = x @ emb.T
    return logits, mx.stack(new_k), mx.stack(new_v)
