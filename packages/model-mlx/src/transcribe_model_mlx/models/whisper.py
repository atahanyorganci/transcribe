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
* `sampler(logits, bias, timestamps, n, last, penultimate, last_timestamp)`: picks the next
  token greedily under Whisper's rules (`SuppressBlank`/`SuppressTokens` via `bias`, and
  `ApplyTimestampRules` when `timestamps`), keeping the rules' state on the device so a
  decoder can schedule the next step before reading the token. Uses no weights.

Precision: the log-mel front end always runs in float32 (power values overflow float16); the
rest runs in `Model.dtype`. Linear layers and the token embedding may be quantized
(`mx.quantize`, affine): a quantized `<name>.weight` comes with `<name>.scales` and
`<name>.biases`, as in `mlx.nn.QuantizedLinear`. Logits are always float32; the self- and
cross-attention caches are in `Model.dtype`.

Only needs mlx and numpy; `transcribe_model_mlx.export.whisper` converts the OpenAI
checkpoints.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import mlx.core as mx
import numpy as np

SAMPLE_RATE = 16_000
N_FFT = 400
HOP_LENGTH = 160
CHUNK_SAMPLES = 30 * SAMPLE_RATE
LN_EPS = 1e-5


@dataclass(frozen=True)
class Dims:
    """Model dimensions, as OpenAI's `whisper.model.ModelDimensions`."""

    n_mels: int
    n_audio_ctx: int
    n_audio_state: int
    n_audio_head: int
    n_audio_layer: int
    n_vocab: int
    n_text_ctx: int
    n_text_state: int
    n_text_head: int
    n_text_layer: int


def hann_window() -> mx.array:
    """Periodic Hann window `[N_FFT]`, as `torch.hann_window`."""
    return mx.array(0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT), dtype=mx.float32)


@dataclass(frozen=True)
class Quantization:
    bits: int
    group_size: int
    mode: str = "affine"


@dataclass
class Model:
    dims: Dims
    # Every tensor: checkpoint parameters (conv kernels in MLX layout `[out, kernel, in]`)
    # and `frontend.mel_filters` [n_mels, N_FFT // 2 + 1].
    weights: dict[str, mx.array]
    dtype: mx.Dtype = mx.float32
    quantization: Quantization | None = None
    window: mx.array = field(default_factory=hann_window)  # a small graph constant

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


def _matmul_t(m: Model, p: dict, prefix: str, x: mx.array) -> mx.array:
    """`x @ W.T` for weight `<prefix>.weight`, quantized or not."""
    w = p[f"{prefix}.weight"]
    if f"{prefix}.scales" not in p:
        return x @ w.T
    q = m.quantization
    return mx.quantized_matmul(x, w, p[f"{prefix}.scales"], p[f"{prefix}.biases"], True, q.group_size, q.bits, q.mode)


def _embed(m: Model, p: dict, prefix: str, tokens: mx.array) -> mx.array:
    """Rows `tokens` of embedding `<prefix>.weight`, quantized or not."""
    w = p[f"{prefix}.weight"]
    if f"{prefix}.scales" not in p:
        return w[tokens]
    q = m.quantization
    s, b = p[f"{prefix}.scales"], p[f"{prefix}.biases"]
    return mx.dequantize(w[tokens], s[tokens], b[tokens], q.group_size, q.bits, q.mode)


def _linear(m: Model, p: dict, prefix: str, x: mx.array) -> mx.array:
    y = _matmul_t(m, p, prefix, x)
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
    x = log_mel(m, p, audio).astype(m.dtype)  # [1, 3000, n_mels], channels last
    x = _gelu(mx.conv1d(x, p["encoder.conv1.weight"], padding=1) + p["encoder.conv1.bias"])
    x = _gelu(mx.conv1d(x, p["encoder.conv2.weight"], stride=2, padding=1) + p["encoder.conv2.bias"])
    x = x + p["encoder.positional_embedding"]
    for i in range(d.n_audio_layer):
        b = f"encoder.blocks.{i}"
        h = _ln(p, f"{b}.attn_ln", x)
        a = _attention(
            _linear(m, p, f"{b}.attn.query", h),
            _linear(m, p, f"{b}.attn.key", h),
            _linear(m, p, f"{b}.attn.value", h),
            d.n_audio_head,
        )
        x = x + _linear(m, p, f"{b}.attn.out", a)
        h = _ln(p, f"{b}.mlp_ln", x)
        x = x + _linear(m, p, f"{b}.mlp.2", _gelu(_linear(m, p, f"{b}.mlp.0", h)))
    x = _ln(p, "encoder.ln_post", x)
    layers = range(d.n_text_layer)
    cross_k = mx.stack([_linear(m, p, f"decoder.blocks.{i}.cross_attn.key", x) for i in layers])
    cross_v = mx.stack([_linear(m, p, f"decoder.blocks.{i}.cross_attn.value", x) for i in layers])
    return cross_k, cross_v


def decoder(m: Model, p: dict, positions, tokens, offset, self_k, self_v, cross_k, cross_v):
    d = m.dims
    x = _embed(m, p, "decoder.token_embedding", tokens) + p["decoder.positional_embedding"][offset]
    write = (positions == offset).reshape(1, d.n_text_ctx, 1)
    mask = mx.where(positions <= offset, 0.0, -mx.inf).astype(m.dtype).reshape(1, 1, 1, d.n_text_ctx)
    new_k, new_v = [], []
    for i in range(d.n_text_layer):
        b = f"decoder.blocks.{i}"
        h = _ln(p, f"{b}.attn_ln", x)
        k = mx.where(write, _linear(m, p, f"{b}.attn.key", h), self_k[i])
        v = mx.where(write, _linear(m, p, f"{b}.attn.value", h), self_v[i])
        new_k.append(k)
        new_v.append(v)
        x = x + _linear(
            m, p, f"{b}.attn.out", _attention(_linear(m, p, f"{b}.attn.query", h), k, v, d.n_text_head, mask)
        )
        h = _ln(p, f"{b}.cross_attn_ln", x)
        a = _attention(_linear(m, p, f"{b}.cross_attn.query", h), cross_k[i], cross_v[i], d.n_text_head)
        x = x + _linear(m, p, f"{b}.cross_attn.out", a)
        h = _ln(p, f"{b}.mlp_ln", x)
        x = x + _linear(m, p, f"{b}.mlp.2", _gelu(_linear(m, p, f"{b}.mlp.0", h)))
    logits = _matmul_t(m, p, "decoder.token_embedding", _ln(p, "decoder.ln", x)).astype(mx.float32)
    return logits, mx.stack(new_k), mx.stack(new_v)


@dataclass(frozen=True)
class SamplerTokens:
    """Token ids the timestamp rules need."""

    eot: int
    no_timestamps: int
    timestamp_begin: int
    # `max_initial_timestamp` (1.0 s) in timestamp steps of 0.02 s.
    max_initial_timestamp: int = 50


def sample(t: SamplerTokens, logits, bias, timestamps, n, last, penultimate, last_timestamp):
    """Greedy choice of the next token, as `whisper.decode` with temperature 0.

    Inputs: `logits` `[1, 1, V]` float32; `bias` `[V]` (`-inf` for suppressed tokens,
    including `SuppressBlank` at the first step); `timestamps` `[1]` bool; the state, `[1]`
    int32 each: `n` tokens sampled so far, the `last` and `penultimate` of them (-1 if none)
    and the `last_timestamp` token sampled (-1 if none).

    Returns the token `[1, 1]` int32, its log-probability `[1]` float32 (after the rules, as
    `GreedyDecoder` sums them), and the next state `(n, last, penultimate, last_timestamp)`.

    With `timestamps`, `ApplyTimestampRules` applies: `<|notimestamps|>` is suppressed;
    timestamps come in pairs (after one, a timestamp or EOT must follow; after two, or a lone
    first one, text or EOT); timestamps never decrease (and a segment cannot end where it
    started); the first token is a timestamp of at most `max_initial_timestamp`; and if the
    timestamp tokens together are likelier than the best text token, a timestamp is forced.
    """
    tb = t.timestamp_begin
    scores = logits.reshape(-1) + bias
    ids = mx.arange(scores.shape[0], dtype=mx.int32)
    is_timestamp = ids >= tb
    first = n == 0
    last_was_timestamp = (n >= 1) & (last >= tb)
    penultimate_was_timestamp = (n < 2) | (penultimate >= tb)
    lower = mx.where(last_was_timestamp & ~penultimate_was_timestamp, last_timestamp, last_timestamp + 1)
    masked = (
        (ids == t.no_timestamps)
        | (last_was_timestamp & penultimate_was_timestamp & is_timestamp)
        | (last_was_timestamp & ~penultimate_was_timestamp & (ids < t.eot))
        | ((last_timestamp >= 0) & is_timestamp & (ids < lower))
        | (first & ~is_timestamp)
        | (first & (ids > tb + t.max_initial_timestamp))
    )
    neg_inf = mx.array(-mx.inf, dtype=mx.float32)
    scores = mx.where(masked & timestamps, neg_inf, scores)
    logprobs = scores - mx.logsumexp(scores)
    timestamp_logprob = mx.logsumexp(mx.where(is_timestamp, logprobs, neg_inf))
    text_logprob = mx.max(mx.where(is_timestamp, neg_inf, logprobs))
    force = timestamps & (timestamp_logprob > text_logprob)
    scores = mx.where(force & ~is_timestamp, neg_inf, scores)
    token = mx.argmax(scores).astype(mx.int32).reshape(1)
    logprob = (scores - mx.logsumexp(scores))[token]
    new_last_timestamp = mx.where(token >= tb, token, last_timestamp)
    return token.reshape(1, 1), logprob, n + 1, token, last, new_last_timestamp


def sampler_fn(t: SamplerTokens):
    """`fn(logits, bias, timestamps, n, last, penultimate, last_timestamp, **weights)`."""

    def fn(*args, **weights):
        return sample(t, *args)

    return fn


def sampler_inputs(m: Model) -> tuple:
    logits = mx.zeros((1, 1, m.dims.n_vocab))
    bias = mx.zeros((m.dims.n_vocab,))
    state = mx.array([0], dtype=mx.int32)
    return (logits, bias, mx.array([True]), state, state, state, state)


def example_inputs(m: Model) -> tuple[tuple, tuple]:
    d = m.dims
    audio = mx.zeros((CHUNK_SAMPLES,))
    cache = mx.zeros((d.n_text_layer, 1, d.n_text_ctx, d.n_text_state), dtype=m.dtype)
    cross = mx.zeros((d.n_text_layer, 1, d.n_audio_ctx, d.n_text_state), dtype=m.dtype)
    tokens = mx.array([[0]], dtype=mx.int32)
    offset = mx.array([0], dtype=mx.int32)
    return (audio,), (tokens, offset, cache, cache, cross, cross)
