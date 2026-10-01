"""NVIDIA Parakeet TDT (FastConformer encoder, LSTM prediction network, token-and-duration
transducer joint) in MLX, as static-shape graphs for export to `.mlxfn`.

Graphs take every weight as a keyword argument (`**weights`), so exported graphs hold no
tensors. Weight names follow the NeMo state dict, with a few tensors derived at conversion
(`transcribe_model_mlx.export.parakeet`): `frontend.window` (the 400-sample Hann window
zero-padded to the FFT size, as `torch.stft` centers it) and `frontend.mel_filters`;
MLX conv layouts; the subsampling output projection's columns reordered for channels-last
features; batch norms folded to `conv.bn_scale`/`conv.bn_shift`; the LSTM's input and
recurrent matrices and biases fused per layer (`lstm.<l>.weight` `[4H, 2H]`,
`lstm.<l>.bias`).

* `encoder(audio [n] f32, length [1] i32) -> (enc [n / 1280 + 1, joint_hidden], enc_length [1] i32)`:
  the first `length` samples of `audio` are speech, the rest padding. Log-mel features
  (NeMo `FilterbankFeatures`), dw-striding subsampling, the conformer layers and the joint's
  encoder projection. Every stage masks the padding the way NeMo masks padded batches, so a
  padded input gives the same frames as an unpadded one: graphs are traced for a few audio
  lengths (buckets) and inputs are padded to the next one.
* `decoder(enc, enc_length, t, label, h, c, count, last_t) -> (tokens [K], frames [K],
  durations [K], t, label, h, c, count, last_t)`: `DECODE_STEPS` (K) steps of NeMo's greedy
  TDT decoding (label looping, batch 1) with the loop state kept on the device, so a caller
  can schedule the next call before reading this one. `tokens[i]` is the token emitted at
  step `i`, or -1; `frames[i]` its encoder frame; `durations[i]` the predicted duration.

Precision: the log-mel front end runs in float32; the rest in `Model.dtype`. Linear layers may
be quantized (`mx.quantize`, affine), as for Whisper.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mlx.core as mx

SAMPLE_RATE = 16_000
N_FFT = 512
HOP_LENGTH = 160
WIN_LENGTH = 400
PREEMPH = 0.97
LOG_GUARD = 2.0**-24
NORM_EPS = 1e-5  # added to the per-feature std
LN_EPS = 1e-5
SUBSAMPLING = 8
FRAME_SECONDS = HOP_LENGTH * SUBSAMPLING / SAMPLE_RATE  # 0.08 s per encoder frame
ATTN_MASK = -10000.0  # NeMo's INF_VAL
DECODE_STEPS = 8
# Audio lengths (samples) the graphs are traced for; longer audio is cut into chunks. Encoder
# time is about proportional to the bucket, so consecutive buckets differ by at most 2x at
# the bottom and 1.5x above 10 s.
AUDIO_BUCKETS = tuple(s * SAMPLE_RATE for s in (5, 10, 15, 20, 30, 45, 60, 90, 120))
# Buckets a runtime warms up when loading; longer ones compile on first use (~10-35 ms).
WARMUP_SAMPLES = 30 * SAMPLE_RATE


@dataclass(frozen=True)
class Dims:
    n_mels: int
    d_model: int
    n_layers: int
    n_heads: int
    ff_dim: int
    conv_kernel: int
    subsampling_channels: int
    pred_hidden: int
    pred_layers: int
    joint_hidden: int
    vocab_size: int  # without blank; blank is `vocab_size`
    num_durations: int


@dataclass(frozen=True)
class Quantization:
    bits: int
    group_size: int
    mode: str = "affine"


@dataclass
class Model:
    dims: Dims
    weights: dict[str, mx.array]
    durations: tuple[int, ...] = (0, 1, 2, 3, 4)
    max_symbols: int = 10
    dtype: mx.Dtype = mx.float32
    quantization: Quantization | None = None

    @property
    def blank(self) -> int:
        return self.dims.vocab_size

    def encoder_fn(self):
        """`fn(audio, length, **weights) -> (enc, enc_length)`."""

        def fn(audio, length, **weights):
            return encoder(self, weights, audio, length)

        return fn

    def decoder_fn(self, steps: int = DECODE_STEPS):
        """`fn(enc, enc_length, t, label, h, c, count, last_t, **weights)`."""

        def fn(enc, enc_length, t, label, h, c, count, last_t, **weights):
            return decode_steps(self, weights, steps, enc, enc_length, t, label, h, c, count, last_t)

        return fn


# Lengths ---------------------------------------------------------------------------------


def mel_frames(samples: int) -> int:
    """STFT frames of `samples` audio (centered, hop 160): all frames of a padded input."""
    return samples // HOP_LENGTH + 1


def conv_length(n):
    """Output length of a stride-2, kernel-3, padding-1 convolution (NeMo `calc_length`)."""
    return (n - 1) // 2 + 1


def encoder_frames(samples: int) -> int:
    """Encoder frames of a padded input of `samples` samples."""
    n = mel_frames(samples)
    for _ in range(3):
        n = conv_length(n)
    return n


def valid_encoder_frames(samples: int) -> int:
    """Encoder frames that hold speech for `samples` valid samples (NeMo's output length)."""
    n = samples // HOP_LENGTH
    for _ in range(3):
        n = math.floor((n - 1) / 2) + 1
    return n


# Front end -------------------------------------------------------------------------------


def log_mel(p: dict, audio: mx.array, length: mx.array) -> tuple[mx.array, mx.array]:
    """NeMo `FilterbankFeatures` (per-feature normalization, no dither): `[n]` audio with
    `length` valid samples -> `[n // 160 + 1, n_mels]` features (float32) and the valid
    frame count `length // 160`. Frames past it are zero."""
    n = audio.shape[0]
    idx = mx.arange(n)
    x = mx.concatenate([audio[:1], audio[1:] - PREEMPH * audio[:-1]])
    x = mx.where(idx < length, x, 0.0)
    pad = N_FFT // 2
    x = mx.pad(x, [(pad, pad)])
    frames = mel_frames(n)
    windows = mx.as_strided(x, shape=(frames, N_FFT), strides=(HOP_LENGTH, 1))
    spectrum = mx.fft.rfft(windows * p["frontend.window"])
    power = mx.abs(spectrum) ** 2
    mel = mx.log(power @ p["frontend.mel_filters"].T + LOG_GUARD)  # [frames, n_mels]
    valid = length // HOP_LENGTH  # [1]
    mask = (mx.arange(frames) < valid)[:, None]
    count = valid.astype(mx.float32)
    reference = mel[0]
    mean = reference + mx.where(mask, mel - reference, 0.0).sum(axis=0) / mx.maximum(count, 1.0)
    variance = mx.where(mask, mel - mean, 0.0).square().sum(axis=0) / (count - 1.0)
    std = mx.where(count > 1, mx.sqrt(variance), 0.0) + NORM_EPS
    return mx.where(mask, (mel - mean) / std, 0.0), valid


# Encoder ---------------------------------------------------------------------------------


def _matmul_t(m: Model, p: dict, prefix: str, x: mx.array) -> mx.array:
    w = p[f"{prefix}.weight"]
    if f"{prefix}.scales" not in p:
        return x @ w.T
    q = m.quantization
    return mx.quantized_matmul(x, w, p[f"{prefix}.scales"], p[f"{prefix}.biases"], True, q.group_size, q.bits, q.mode)


def _linear(m: Model, p: dict, prefix: str, x: mx.array) -> mx.array:
    bias = p.get(f"{prefix}.bias")
    if bias is not None and f"{prefix}.scales" not in p:
        return mx.addmm(bias, x, p[f"{prefix}.weight"].T)
    y = _matmul_t(m, p, prefix, x)
    return y if bias is None else y + bias


def _ln(p: dict, prefix: str, x: mx.array) -> mx.array:
    return mx.fast.layer_norm(x, p[f"{prefix}.weight"], p[f"{prefix}.bias"], LN_EPS)


def _time_mask(x: mx.array, length: mx.array, axis: int) -> mx.array:
    shape = [1] * x.ndim
    shape[axis] = x.shape[axis]
    keep = (mx.arange(x.shape[axis]) < length).reshape(shape)
    return mx.where(keep, x, mx.zeros((), dtype=x.dtype))


def _stage_length(n: mx.array) -> mx.array:
    """NeMo `calculate_conv_output_size` on float lengths: floor((n - 1) / 2) + 1."""
    return (mx.floor((n.astype(mx.float32) - 1.0) / 2.0) + 1.0).astype(mx.int32)


def subsample(m: Model, p: dict, mel: mx.array, length: mx.array) -> tuple[mx.array, mx.array]:
    """dw_striding subsampling (factor 8) with NeMo's per-stage length masks:
    `[frames, n_mels]` -> `[frames / 8, d_model]` and the valid length."""
    channels = m.dims.subsampling_channels
    x = mel.astype(m.dtype)[None, :, :, None]  # [1, T, F, 1], NHWC
    x = _time_mask(x, length, 1)
    x = mx.conv2d(x, p["encoder.pre_encode.conv.0.weight"], stride=2, padding=1) + p["encoder.pre_encode.conv.0.bias"]
    length = _stage_length(length)
    x = _time_mask(mx.maximum(x, 0), length, 1)
    for dw, pw in ((2, 3), (5, 6)):
        x = mx.conv2d(x, p[f"encoder.pre_encode.conv.{dw}.weight"], stride=2, padding=1, groups=channels)
        x = x + p[f"encoder.pre_encode.conv.{dw}.bias"]
        length = _stage_length(length)
        x = _linear(m, p, f"encoder.pre_encode.conv.{pw}", x)  # 1x1 convolution
        x = _time_mask(mx.maximum(x, 0), length, 1)
    t, f = x.shape[1], x.shape[2]
    x = x.reshape(t, f * channels)  # columns reordered at conversion to (freq, channel)
    return _linear(m, p, "encoder.pre_encode.out", x), length


def relative_positions(t: int, d: int) -> mx.array:
    """NeMo `RelPositionalEncoding` for `t` frames: `[2t - 1, d]` for positions t-1 … -(t-1)."""
    positions = mx.arange(t - 1, -t, -1, dtype=mx.float32)[:, None]
    div = mx.exp(mx.arange(0, d, 2, dtype=mx.float32) * -(math.log(10000.0) / d))
    angles = positions * div
    return mx.stack([mx.sin(angles), mx.cos(angles)], axis=-1).reshape(2 * t - 1, d)


def _attention(m: Model, p: dict, prefix: str, x: mx.array, pos: mx.array, key_mask: mx.array) -> mx.array:
    """Transformer-XL relative-position attention (NeMo `RelPositionMultiHeadAttention`)."""
    t, d = x.shape
    h = m.dims.n_heads
    dk = d // h

    def heads(y):
        return y.reshape(-1, h, dk).transpose(1, 0, 2)  # [h, n, dk]

    q = heads(_matmul_t(m, p, f"{prefix}.linear_q", x))
    k = heads(_matmul_t(m, p, f"{prefix}.linear_k", x))
    v = heads(_matmul_t(m, p, f"{prefix}.linear_v", x))
    pp = heads(_matmul_t(m, p, f"{prefix}.linear_pos", pos))  # [h, 2t - 1, dk]
    q_u = q + p[f"{prefix}.pos_bias_u"][:, None, :]
    q_v = q + p[f"{prefix}.pos_bias_v"][:, None, :]
    bd = q_v @ pp.transpose(0, 2, 1)  # [h, t, 2t - 1]
    # rel_shift: bd[h, i, t - 1 - i + j], the score for relative position i - j.
    bd = mx.as_strided(bd, shape=(h, t, t), strides=(t * (2 * t - 1), 2 * t - 2, 1), offset=t - 1)
    scale = dk**-0.5
    bias = mx.where(key_mask, bd * scale, mx.array(ATTN_MASK, dtype=bd.dtype))
    out = mx.fast.scaled_dot_product_attention(q_u[None], k[None], v[None], scale=scale, mask=bias[None])
    return _matmul_t(m, p, f"{prefix}.linear_out", out[0].transpose(1, 0, 2).reshape(t, d))


def _convolution(m: Model, p: dict, prefix: str, x: mx.array, length: mx.array) -> mx.array:
    y = _matmul_t(m, p, f"{prefix}.pointwise_conv1", x)
    a, b = mx.split(y, 2, axis=-1)
    y = _time_mask(a * mx.sigmoid(b), length, 0)
    y = mx.conv1d(
        y[None], p[f"{prefix}.depthwise_conv.weight"], padding=(m.dims.conv_kernel - 1) // 2, groups=y.shape[-1]
    )[0]
    y = y * p[f"{prefix}.bn_scale"] + p[f"{prefix}.bn_shift"]
    return _matmul_t(m, p, f"{prefix}.pointwise_conv2", y * mx.sigmoid(y))


def _feed_forward(m: Model, p: dict, prefix: str, x: mx.array) -> mx.array:
    y = _matmul_t(m, p, f"{prefix}.linear1", x)
    return _matmul_t(m, p, f"{prefix}.linear2", y * mx.sigmoid(y))


def conformer(m: Model, p: dict, x: mx.array, length: mx.array) -> mx.array:
    """The conformer layers: `[t, d_model]` with `length` valid frames."""
    t = x.shape[0]
    pos = relative_positions(t, m.dims.d_model).astype(m.dtype)
    key_mask = (mx.arange(t) < length)[None, None, :]
    for i in range(m.dims.n_layers):
        b = f"encoder.layers.{i}"
        x = x + 0.5 * _feed_forward(m, p, f"{b}.feed_forward1", _ln(p, f"{b}.norm_feed_forward1", x))
        x = x + _attention(m, p, f"{b}.self_attn", _ln(p, f"{b}.norm_self_att", x), pos, key_mask)
        x = x + _convolution(m, p, f"{b}.conv", _ln(p, f"{b}.norm_conv", x), length)
        x = x + 0.5 * _feed_forward(m, p, f"{b}.feed_forward2", _ln(p, f"{b}.norm_feed_forward2", x))
        x = _ln(p, f"{b}.norm_out", x)
    return x


def encoder(m: Model, p: dict, audio: mx.array, length: mx.array) -> tuple[mx.array, mx.array]:
    mel, mel_length = log_mel(p, audio, length)
    x, enc_length = subsample(m, p, mel, mel_length)
    x = conformer(m, p, x, enc_length)
    return _linear(m, p, "joint.enc", x), enc_length


# Decoder ---------------------------------------------------------------------------------


def predict(m: Model, p: dict, label: mx.array, h: mx.array, c: mx.array):
    """Prediction network: embedding of `label` (blank embeds to zeros) through the LSTM
    layers, projected by the joint. `h`, `c`: `[layers, 1, H]`."""
    x = p["decoder.prediction.embed.weight"][label]  # [1, H]
    hs, cs = [], []
    for layer in range(m.dims.pred_layers):
        gates = _linear(m, p, f"lstm.{layer}", mx.concatenate([x, h[layer]], axis=-1))
        i, f, g, o = mx.split(gates, 4, axis=-1)
        c_new = mx.sigmoid(f) * c[layer] + mx.sigmoid(i) * mx.tanh(g)
        x = mx.sigmoid(o) * mx.tanh(c_new)
        hs.append(x)
        cs.append(c_new)
    return _linear(m, p, "joint.pred", x), mx.stack(hs), mx.stack(cs)


def decode_steps(m: Model, p: dict, steps, enc, enc_length, t, label, h, c, count, last_t):
    """`steps` greedy TDT steps. One step evaluates the joint at frame `t` with the
    prediction for the last emitted label (NeMo `tdt_label_looping`, batch 1):

    - the best token and the best duration are chosen independently;
    - a blank with duration 0 advances one frame;
    - a non-blank token is emitted at frame `t`, and the prediction network consumes it;
    - after `max_symbols` emissions at one frame without advancing, the frame advances by one.

    Steps after the last frame (`t >= enc_length`) change nothing and emit nothing."""
    blank = m.blank
    durations = mx.array(m.durations, dtype=mx.int32)
    last_frame = mx.maximum(enc_length - 1, 0)
    tokens, frames, lengths = [], [], []
    for _ in range(steps):
        active = t < enc_length
        frame = mx.minimum(t, last_frame)
        g, h_new, c_new = predict(m, p, label, h, c)
        z = mx.maximum(enc[frame] + g, 0)  # [1, joint_hidden]
        logits = _linear(m, p, "joint.joint_net.2", z)[0]
        token = mx.argmax(logits[: blank + 1]).astype(mx.int32).reshape(1)
        duration = durations[mx.argmax(logits[blank + 1 :])].reshape(1)
        is_blank = token == blank
        duration = mx.where(is_blank & (duration == 0), 1, duration)
        emit = active & ~is_blank
        t_label = t
        t = mx.where(active, t + duration, t)
        count = mx.where(emit, mx.where(last_t == t_label, count + 1, 1), count)
        last_t = mx.where(emit, t_label, last_t)
        force = emit & (count >= m.max_symbols) & (last_t == t) & (t < enc_length)
        t = t + force.astype(mx.int32)
        label = mx.where(emit, token, label)
        h = mx.where(emit, h_new, h)
        c = mx.where(emit, c_new, c)
        tokens.append(mx.where(emit, token, -1))
        frames.append(t_label)
        lengths.append(duration)
    return (
        mx.concatenate(tokens),
        mx.concatenate(frames),
        mx.concatenate(lengths),
        t,
        label,
        h,
        c,
        count,
        last_t,
    )


def initial_state(m: Model) -> tuple:
    """Decoder state before the first step: frame 0, the blank label (NeMo's start-of-
    sequence), zero LSTM state, no emissions."""
    shape = (m.dims.pred_layers, 1, m.dims.pred_hidden)
    i32 = lambda v: mx.array([v], dtype=mx.int32)  # noqa: E731
    return i32(0), i32(m.blank), mx.zeros(shape, m.dtype), mx.zeros(shape, m.dtype), i32(0), i32(-1)


def example_inputs(m: Model) -> tuple[list[tuple], list[tuple]]:
    """Encoder and decoder inputs for every audio bucket."""
    encoder_inputs, decoder_inputs = [], []
    length = mx.array([0], dtype=mx.int32)
    for n in AUDIO_BUCKETS:
        encoder_inputs.append((mx.zeros((n,)), length))
        enc = mx.zeros((encoder_frames(n), m.dims.joint_hidden), dtype=m.dtype)
        decoder_inputs.append((enc, length, *initial_state(m)))
    return encoder_inputs, decoder_inputs
