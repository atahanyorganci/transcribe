"""OpenAI Whisper: PyTorch modules for coremltools (built on openai-whisper's), the export
of Whisper packages, and `Whisper`, the Python twin of the Rust decoder.

The package (`docs/spec/whisper-package.md`, Core ML models) has three models, and a fourth
on multilingual checkpoints:

* `frontend` (float32, CPU), one function per encoder window `audio_<samples>` (10, 20 and
  30 s): `audio [n] -> mel [1, n_mels, n / 160]`, `whisper.log_mel_spectrogram` with the
  STFT as a convolution with a windowed Fourier basis;
* `encoder` (float16, Neural Engine), the same functions: `mel -> (cross_k, cross_v)`
  `[n_text_layer, n / 320, n_text_state]` float16, the cross-attention keys and values of
  every decoder layer (short windows use the first positional embeddings);
* `decoder` (float16, 6-bit weights, Neural Engine), stateful: one token per call,
  `(token [1, 1] i32, offset [1] i32, cross_mask [1, 1, 1, n_audio_ctx] f16) -> logits
  [1, n_vocab] f16`, with the states `k_cache`, `v_cache` `[n_text_layer,
  decoder_positions, n_text_state]` (the token's keys and values written in place at
  `offset`) and `cross_k`, `cross_v` `[n_text_layer, n_audio_ctx, n_text_state]`, which the
  host fills from the encoder once per window. `cross_mask` is 0 for the window's frames
  and -10000 for the rest of the state;
* `prompt` (multilingual checkpoints but large-v3, `NO_PROMPT_CHECKPOINTS`; float16, the
  decoder's 6-bit weights, Neural Engine), stateless, for the shortest encoder length
  (`prompt_samples`: 10 s for large-v3-turbo, 30 s for the others): the decoder over the
  prompt's first `PROMPT_TOKENS` tokens (start of transcript, language, task) in one call,
  `(tokens [1, 3] i32, cross_k, cross_v [n_text_layer, frames, n_text_state] f16) ->
  (logits [3, n_vocab] f16, k, v [n_text_layer, 3, n_text_state] f16)`, every position's
  logits and the keys and values the decoder would leave in its caches. The hosts pass the
  encoder's outputs as its inputs and write `k` and `v` into the caches: three steps become
  one call (turbo 8.4 -> 2.5 ms, REC-0031). One length only: each function holds its own
  copy of the decoder's weights on the Neural Engine; over all 1,500 positions (padded
  inputs) the call took 34.8 ms on large-v3. Not for large-v3: its decoder's 575 MB, again
  on the Neural Engine, bought 2 % of its time.

The self-attention caches hold `DECODER_POSITIONS` (256) positions, not `n_text_ctx` (448):
a window decodes at most `max_tokens` (224) after a prompt of at most 4 tokens. Writing the
token's row in place (a dynamic `slice_update`) instead of blending the whole cache with a
one-hot mask, and attending over 256 positions, makes a large-v3-turbo step 13 % faster
with the same logits (REC-0029).

Whisper's token suppression and timestamp rules run on the host: `decode.whisper.sample`,
and `whisper::sample` in Rust.

Attention is written out (matmul, softmax) rather than with `scaled_dot_product_attention`:
the Neural Engine fails to compile a masked SDPA that reads a state (error -14).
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
import whisper

from transcribe_models import manifest as manifests
from transcribe_models import package as cpkg
from transcribe_models import paths
from transcribe_models import reference as refs
from transcribe_models.decode import whisper as dw
from transcribe_models.reference import whisper as rw

# 3: multilingual packages add the `prompt` model (REC-0031); 2: in-place caches of
# `DECODER_POSITIONS` (REC-0029).
COREML_VERSION = 3
# Tokens the prompt model takes: start of transcript, language and task.
PROMPT_TOKENS = 3
# Multilingual checkpoints exported without a prompt model: it holds the decoder's weights
# again, and large-v3's (575 MB) buy 2 % of its time (REC-0031).
NO_PROMPT_CHECKPOINTS = ("large-v3", "large")


def has_prompt_model(name: str, reference: whisper.Whisper) -> bool:
    """Whether checkpoint `name`'s package gets a `prompt` model (REC-0031)."""
    return reference.is_multilingual and name not in NO_PROMPT_CHECKPOINTS


# Seconds of the reference clip in the short-window reference case: one window at 10 s.
SHORT_CASE_SECONDS = 8.0
# Positions of the decoder's self-attention caches: the longest prompt (4 tokens:
# start of transcript, language, task, no timestamps) and `max_tokens` (224).
DECODER_POSITIONS = 256
SAMPLE_RATE = 16_000
N_FFT = 400
HOP_LENGTH = 160
CHUNK_SAMPLES = 30 * SAMPLE_RATE
# Encoder input lengths: Whisper's 30 s window, and 10 and 20 s for short audio.
AUDIO_BUCKETS = (10 * SAMPLE_RATE, 20 * SAMPLE_RATE, CHUNK_SAMPLES)
# Checkpoints exported with the short encoder lengths (10 and 20 s) as well as 30 s
# (REC-0016): smaller models, given a window shorter than 30 s, often don't end the
# transcript and decode the same audio again until the token limit.
SHORT_WINDOW_CHECKPOINTS = ("large-v3", "large-v3-turbo")


def audio_buckets(name: str) -> tuple[int, ...]:
    """Encoder input lengths exported for checkpoint `name`."""
    return AUDIO_BUCKETS if name in SHORT_WINDOW_CHECKPOINTS else (CHUNK_SAMPLES,)


ATTN_MASK = -10000.0


def function_name(samples: int) -> str:
    return f"audio_{samples}"


# PyTorch modules ---------------------------------------------------------------------------


class Frontend(torch.nn.Module):
    """`whisper.log_mel_spectrogram` of a zero-padded window, with the STFT as a strided
    convolution."""

    def __init__(self, n_mels: int):
        super().__init__()
        window = torch.hann_window(N_FFT, dtype=torch.float64)
        n = torch.arange(N_FFT, dtype=torch.float64)
        k = torch.arange(N_FFT // 2 + 1, dtype=torch.float64)[:, None]
        angle = 2 * math.pi * k * n / N_FFT
        basis = torch.cat([torch.cos(angle) * window, -torch.sin(angle) * window])
        self.register_buffer("basis", basis.float()[:, None, :])
        assets = Path(whisper.__file__).parent / "assets"
        filters = np.load(assets / "mel_filters.npz")[f"mel_{n_mels}"]
        self.register_buffer("filters", torch.from_numpy(filters).float())

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        pad = N_FFT // 2
        x = F.pad(audio[None, None], (pad, pad), mode="reflect")
        spectrum = F.conv1d(x, self.basis, stride=HOP_LENGTH)[..., :-1]  # [1, 2B, T]
        bins = self.filters.shape[1]
        power = spectrum[:, :bins] ** 2 + spectrum[:, bins:] ** 2
        mel = torch.matmul(self.filters, power)  # [1, n_mels, T]
        log = torch.log10(torch.clamp(mel, min=1e-10))
        log = torch.maximum(log, log.max() - 8.0)
        return (log + 4.0) / 4.0


class Encoder(torch.nn.Module):
    """openai-whisper's `AudioEncoder` for `frames` mel frames (the first `frames / 2`
    positional embeddings), then every decoder layer's cross-attention keys and values."""

    def __init__(self, model: whisper.Whisper, frames: int):
        super().__init__()
        self.encoder = model.encoder
        self.keys = torch.nn.ModuleList(b.cross_attn.key for b in model.decoder.blocks)
        self.values = torch.nn.ModuleList(b.cross_attn.value for b in model.decoder.blocks)
        self.positions = frames // 2

    def forward(self, mel: torch.Tensor):
        e = self.encoder
        x = F.gelu(e.conv1(mel))
        x = F.gelu(e.conv2(x)).permute(0, 2, 1)
        x = x + e.positional_embedding[: self.positions]
        for block in e.blocks:
            x = block(x)
        x = e.ln_post(x)
        return torch.cat([k(x) for k in self.keys]), torch.cat([v(x) for v in self.values])


def _attention(q, k, v, heads: int, d: int, mask=None):
    """Multi-head attention, written out: `q` `[1, T, d]`, `k`/`v` `[1, S, d]`. Dimensions are
    Python ints, so tracing records no shape arithmetic."""
    hd = d // heads
    q = q.reshape(1, -1, heads, hd).transpose(1, 2)
    k = k.reshape(1, -1, heads, hd).transpose(1, 2)
    v = v.reshape(1, -1, heads, hd).transpose(1, 2)
    scores = (q @ k.transpose(-1, -2)) * hd**-0.5
    if mask is not None:
        scores = scores + mask
    return (torch.softmax(scores, dim=-1) @ v).transpose(1, 2).reshape(1, -1, d)


class Decoder(torch.nn.Module):
    """One token of openai-whisper's `TextDecoder` with the caches as states."""

    def __init__(self, model: whisper.Whisper):
        super().__init__()
        d = model.dims
        self.decoder = model.decoder
        self.heads = d.n_text_head
        self.d = d.n_text_state
        self.ctx = DECODER_POSITIONS
        shape = (d.n_text_layer, DECODER_POSITIONS, d.n_text_state)
        cross = (d.n_text_layer, d.n_audio_ctx, d.n_text_state)
        self.register_buffer("k_cache", torch.zeros(shape))
        self.register_buffer("v_cache", torch.zeros(shape))
        self.register_buffer("cross_k", torch.zeros(cross))
        self.register_buffer("cross_v", torch.zeros(cross))

    def forward(self, token: torch.Tensor, offset: torch.Tensor, cross_mask: torch.Tensor) -> torch.Tensor:
        dec = self.decoder
        ctx = self.ctx
        x = dec.token_embedding(token) + dec.positional_embedding[offset][None]  # [1, 1, D]
        positions = torch.arange(ctx)
        mask = torch.where(positions <= offset, 0.0, ATTN_MASK).reshape(1, 1, 1, ctx)
        for i, block in enumerate(dec.blocks):
            h = block.attn_ln(x)
            q, k, v = block.attn.query(h), block.attn.key(h), block.attn.value(h)
            self.k_cache[i : i + 1, offset : offset + 1] = k
            self.v_cache[i : i + 1, offset : offset + 1] = v
            a = _attention(q, self.k_cache[i : i + 1], self.v_cache[i : i + 1], self.heads, self.d, mask)
            x = x + block.attn.out(a)
            q = block.cross_attn.query(block.cross_attn_ln(x))
            a = _attention(q, self.cross_k[i : i + 1], self.cross_v[i : i + 1], self.heads, self.d, cross_mask)
            x = x + block.cross_attn.out(a)
            x = x + block.mlp(block.mlp_ln(x))
        return dec.ln(x)[0] @ dec.token_embedding.weight.T  # [1, n_vocab]


class Prompt(torch.nn.Module):
    """openai-whisper's `TextDecoder` over `n` tokens at offsets 0 to n - 1 in one call, with
    one encoder length's cross-attention keys and values as inputs (every frame valid):
    `(tokens [1, n], cross_k, cross_v [layers, frames, d]) -> (logits [n, n_vocab], k, v
    [layers, n, d])`: every position's logits (the first picks the language and gives the
    no-speech probability) and the keys and values `Decoder` would leave in its caches."""

    def __init__(self, model: whisper.Whisper, n: int):
        super().__init__()
        d = model.dims
        self.decoder = model.decoder
        self.heads, self.d, self.n = d.n_text_head, d.n_text_state, n
        causal = torch.triu(torch.full((n, n), ATTN_MASK), diagonal=1)
        self.register_buffer("causal", causal.reshape(1, 1, n, n))

    def forward(self, tokens, cross_k, cross_v):
        dec = self.decoder
        x = dec.token_embedding(tokens) + dec.positional_embedding[: self.n][None]  # [1, n, D]
        ks, vs = [], []
        for i, block in enumerate(dec.blocks):
            h = block.attn_ln(x)
            q, k, v = block.attn.query(h), block.attn.key(h), block.attn.value(h)
            ks.append(k)
            vs.append(v)
            x = x + block.attn.out(_attention(q, k, v, self.heads, self.d, self.causal))
            q = block.cross_attn.query(block.cross_attn_ln(x))
            a = _attention(q, cross_k[i : i + 1], cross_v[i : i + 1], self.heads, self.d)
            x = x + block.cross_attn.out(a)
            x = x + block.mlp(block.mlp_ln(x))
        return dec.ln(x)[0] @ dec.token_embedding.weight.T, torch.cat(ks), torch.cat(vs)


# Conversion ----------------------------------------------------------------------------


def _convert(source, inputs, outputs, precision, out: Path, states=None) -> Path:
    model = ct.convert(
        source,
        inputs=inputs,
        outputs=outputs,
        states=states,
        minimum_deployment_target=cpkg.TARGET,
        compute_precision=precision,
        skip_model_load=True,
    )
    model.save(str(out))
    return out


def _exported(module: torch.nn.Module, example: tuple):
    with torch.inference_mode():
        return torch.export.export(module.eval(), example).run_decompositions({})


# Package name suffix per weight compression of the encoder and decoder
# (`package.COMPRESSION`). The decoder reads all its weights for every token; on an
# M4's Neural Engine a large-v3 step takes 34 ms in float16 and 22 ms with int8. Not offered:
# 4-bit uniform palettes per 16 output channels (17.6 ms, but large-v3 transcribes JFK as
# "andSSSS…"), and int4 per block of 32 inputs (the Neural Engine fails to compile it).
# 6-bit palettes are the default (REC-0017; measured in REC-0011): 20.7 ms per step.
SUFFIX = {"pal6": "", "int8": "-int8", "fp16": "-fp16"}


def convert_models(
    reference: whisper.Whisper,
    tmp: Path,
    compression: str = "pal6",
    buckets: tuple[int, ...] = AUDIO_BUCKETS,
    prompt: bool = False,
) -> list[cpkg.Model]:
    """The three models, and the prompt model with `prompt`; `compression` applies to the
    encoder, the decoder and the prompt model."""
    d = reference.dims
    palettes = cpkg.KMeansPalettes(6)
    for p in reference.parameters():
        p.requires_grad_(False)
    frontends, encoders = {}, {}
    for samples in buckets:
        name = function_name(samples)
        frames = samples // HOP_LENGTH
        frontends[name] = _convert(
            _exported(Frontend(d.n_mels), (torch.zeros(samples),)),
            [ct.TensorType("audio", shape=(samples,))],
            [ct.TensorType("mel")],
            ct.precision.FLOAT32,
            tmp / f"frontend_{samples}.mlpackage",
        )
        encoders[name] = _convert(
            _exported(Encoder(reference, frames), (torch.zeros(1, d.n_mels, frames),)),
            [ct.TensorType("mel", shape=(1, d.n_mels, frames))],
            [ct.TensorType("cross_k", dtype=np.float16), ct.TensorType("cross_v", dtype=np.float16)],
            ct.precision.FLOAT16,
            tmp / f"encoder_{samples}.mlpackage",
        )
        encoders[name] = cpkg.compress(
            encoders[name], tmp / f"encoder_{samples}-{compression}.mlpackage", compression, palettes
        )
    # States need the TorchScript frontend.
    i32 = torch.int32
    example = (torch.zeros(1, 1, dtype=i32), torch.zeros(1, dtype=i32), torch.zeros(1, 1, 1, d.n_audio_ctx))
    traced = torch.jit.trace(Decoder(reference).eval(), example, check_trace=False)
    cache = (d.n_text_layer, DECODER_POSITIONS, d.n_text_state)
    cross = (d.n_text_layer, d.n_audio_ctx, d.n_text_state)

    def state(name, shape):
        return ct.StateType(wrapped_type=ct.TensorType(shape=shape, dtype=np.float16), name=name)

    decoder = _convert(
        traced,
        [
            ct.TensorType("token", shape=(1, 1), dtype=np.int32),
            ct.TensorType("offset", shape=(1,), dtype=np.int32),
            ct.TensorType("cross_mask", shape=(1, 1, 1, d.n_audio_ctx), dtype=np.float16),
        ],
        [ct.TensorType("logits", dtype=np.float16)],
        ct.precision.FLOAT16,
        tmp / "decoder.mlpackage",
        states=[state("k_cache", cache), state("v_cache", cache), state("cross_k", cross), state("cross_v", cross)],
    )
    decoder = cpkg.compress(decoder, tmp / f"decoder-{compression}.mlpackage", compression, palettes)
    names = list(frontends)
    description = cpkg.COMPRESSION[compression]
    models = [
        cpkg.Model("frontend", cpkg.save_multifunction(frontends, tmp / "frontend.mlpackage"), "cpu", names),
        cpkg.Model("encoder", cpkg.save_multifunction(encoders, tmp / "encoder.mlpackage"), "ane", names, description),
        cpkg.Model("decoder", decoder, "ane", compression=description),
    ]
    if prompt:
        n = PROMPT_TOKENS
        window = (d.n_text_layer, buckets[0] // HOP_LENGTH // 2, d.n_text_state)  # the shortest length
        example = (torch.zeros(1, n, dtype=i32), torch.zeros(window), torch.zeros(window))
        prompt = _convert(
            _exported(Prompt(reference, n), example),
            [
                ct.TensorType("tokens", shape=(1, n), dtype=np.int32),
                ct.TensorType("cross_k", shape=window, dtype=np.float16),
                ct.TensorType("cross_v", shape=window, dtype=np.float16),
            ],
            [
                ct.TensorType("logits", dtype=np.float16),
                ct.TensorType("k", dtype=np.float16),
                ct.TensorType("v", dtype=np.float16),
            ],
            ct.precision.FLOAT16,
            tmp / "prompt.mlpackage",
        )
        # The decoder's palettes (`palettes` caches them by tensor): the same weights.
        prompt = cpkg.compress(prompt, tmp / f"prompt-{compression}.mlpackage", compression, palettes)
        models.append(cpkg.Model("prompt", prompt, "ane", compression=description))
    return models


# Python twin of the Rust decoder -------------------------------------------------------


class Whisper(dw.Whisper):
    """A Whisper package: the decoding of `decode.whisper.Whisper` with the package's Core ML
    models, one token per decoder call and the prompt in one call where the package has a
    `prompt` model. `encode` writes the window's cross-attention keys and values into the
    decoder's state and returns the window's cross-attention mask."""

    def __init__(self, directory: Path, short_windows: bool = True, compute_units: dict[str, str] | None = None):
        super().__init__(directory, short_windows)
        units = compute_units or {}
        self.frontends = {
            n: cpkg.load(directory, "frontend", function_name(n), units.get("frontend")) for n in self.buckets
        }
        self.encoders = {
            n: cpkg.load(directory, "encoder", function_name(n), units.get("encoder")) for n in self.buckets
        }
        self.decoder = cpkg.load(directory, "decoder", None, units.get("decoder"))
        self.state = self.decoder.make_state()
        has_prompt = "prompt" in manifests.read(directory)["models"] and self.config.get("prompt_tokens")
        self.prompt_model = cpkg.load(directory, "prompt", None, units.get("prompt")) if has_prompt else None
        self.encoded = None  # (encoder length, cross_k, cross_v) of the window, for the prompt model

    def encode(self, window: np.ndarray) -> np.ndarray:
        n = min((b for b in self.buckets if b >= len(window)), default=self.config["chunk_samples"])
        padded = np.zeros(n, np.float32)
        padded[: len(window)] = window[:n]
        mel = self.frontends[n].predict({"audio": padded})["mel"]
        out = self.encoders[n].predict({"mel": mel})
        d = self.dims
        frames = out["cross_k"].shape[1]
        for name in ("cross_k", "cross_v"):
            # coremltools writes states from float32 (float16 values convert back exactly).
            full = np.zeros((d["n_text_layer"], d["n_audio_ctx"], d["n_text_state"]), np.float32)
            full[:, :frames] = out[name]
            self.state.write_state(name, full)
        self.encoded = (n, np.asarray(out["cross_k"], np.float16), np.asarray(out["cross_v"], np.float16))
        mask = np.full((1, 1, 1, d["n_audio_ctx"]), ATTN_MASK, np.float32)
        mask[..., :frames] = 0.0
        return mask

    def step(self, token: int, offset: int, cross_mask: np.ndarray) -> np.ndarray:
        """Logits (`[n_vocab]` float32) of `token` at `offset`; writes its keys/values."""
        out = self.decoder.predict(
            {
                "token": np.array([[token]], np.int32),
                "offset": np.array([offset], np.int32),
                "cross_mask": cross_mask,
            },
            state=self.state,
        )
        return np.array(out["logits"], dtype=np.float32, copy=True).reshape(-1)

    def prompt_block(self, tokens: list[int], cross_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        """The prompt model on the window's encoder outputs if the window was encoded at the
        prompt model's length (`prompt_samples`), as the Rust decoder runs it; its keys and
        values written into the decoder's caches. None otherwise."""
        if self.prompt_model is None:
            return None
        if self.encoded[0] != self.config.get("prompt_samples"):
            return None  # the window wasn't encoded at the prompt model's length
        _, cross_k, cross_v = self.encoded
        out = self.prompt_model.predict(
            {"tokens": np.array([tokens], np.int32), "cross_k": cross_k, "cross_v": cross_v}
        )
        d = self.dims
        for name, rows in (("k_cache", out["k"]), ("v_cache", out["v"])):
            # Rows past the prompt are stale and masked, as in the Rust decoder's caches.
            full = np.asarray(self.state.read_state(name), np.float32).copy()
            full[:, : len(tokens)] = rows
            self.state.write_state(name, full)
        logits = np.array(out["logits"], dtype=np.float32, copy=True).reshape(len(tokens), d["n_vocab"])
        return logits[0], logits[-1]


# Export ----------------------------------------------------------------------------------


def pytorch_reference(name: str) -> dict:
    """openai-whisper (float32, CPU) on the reference clip: checks the PyTorch modules
    against it (log-mel, cross keys) and returns its transcripts without and with
    timestamps. Meant for a child process (`verify`)."""
    reference = rw.load(name)
    audio = whisper.pad_or_trim(refs.reference_audio())
    d = reference.dims
    mel_ref = whisper.log_mel_spectrogram(torch.from_numpy(audio), n_mels=d.n_mels)
    with torch.inference_mode():
        mel = Frontend(d.n_mels)(torch.from_numpy(audio))[0]
        k, _ = Encoder(reference, mel_ref.shape[-1])(mel_ref[None])
        features = reference.encoder(mel_ref[None])
        k_ref = torch.cat([b.cross_attn.key(features) for b in reference.decoder.blocks])
    out = {
        "mel_err": float((mel - mel_ref).abs().max()),
        "k_err": float((k - k_ref).abs().max() / k_ref.abs().max()),
    }
    for timestamps in (False, True):
        options = whisper.DecodingOptions(language="en", without_timestamps=not timestamps, fp16=False)
        out[f"text_{timestamps}"] = whisper.decode(reference, mel_ref, options).text
    return out


def verify(out: Path, name: str) -> None:
    """Checks the PyTorch modules against openai-whisper in float32 (log-mel and cross
    keys of the reference clip), then the package's transcripts of the reference clip
    (without and with timestamps) against PyTorch's by word error rate. PyTorch runs in a
    child process: after large-v3 ran in the same process, the Core ML twin crashed
    (segmentation fault in NumPy on Core ML's outputs)."""
    import multiprocessing

    from transcribe_models.eval import wer

    with multiprocessing.get_context("spawn").Pool(1) as pool:
        ref = pool.apply(pytorch_reference, (name,))
    print(
        f"  PyTorch modules vs whisper: log-mel max|Δ| {ref['mel_err']:.1e}, cross keys max|Δ|/max {ref['k_err']:.1e}"
    )
    assert ref["mel_err"] < 1e-3 and ref["k_err"] < 1e-4, "the PyTorch modules differ from openai-whisper"
    audio = whisper.pad_or_trim(refs.reference_audio())
    exported = Whisper(out, short_windows=False)
    normalize = wer.normalizer("en")
    for timestamps in (False, True):
        expected_text = ref[f"text_{timestamps}"]
        window = exported.decode_window(audio, language=None if not timestamps else "en", timestamps=timestamps)
        text = exported.vocab.decode([t for t in window.tokens if t < len(exported.vocab.tokens)]).strip()
        error = wer.errors(normalize(expected_text), normalize(text)).wer
        label = "timestamps" if timestamps else "text"
        print(f"  {label} coreml:  {text!r}\n  {label} whisper: {expected_text.strip()!r}\n  WER {error:.1%}")
        assert window.language == "en", window.language
        assert error <= refs.SANITY_WER, f"{label}: transcript differs from PyTorch's by {error:.1%} of words"


def reference_cases(out: Path) -> dict:
    """`reference.json`: transcripts by the Python twin (Core ML, the package's compute
    units): the reference clip without and with timestamps, with 30 s windows and, if the
    package has shorter encoder lengths, with short windows, then also its first
    `SHORT_CASE_SECONDS` without timestamps (a window at the shortest length, which the
    prompt model takes); the long-form clip with timestamps in the last of those modes (the
    default)."""
    root = paths.repo_root()
    results = []
    config = json.loads((out / "config.json").read_text())
    modes = (False, True) if len(config["audio_buckets"]) > 1 else (False,)
    for short_windows in modes:
        exported = Whisper(out, short_windows=short_windows)
        cases = [(refs.REFERENCE_AUDIO, False, None), (refs.REFERENCE_AUDIO, True, None)]
        if short_windows:
            cases.append((refs.REFERENCE_AUDIO, False, SHORT_CASE_SECONDS))
        if short_windows == modes[-1] and (root / refs.LONG_AUDIO).exists():
            cases.append((refs.LONG_AUDIO, True, None))
        for audio_path, timestamps, seconds in cases:
            audio = refs.read_wav(root / audio_path)
            if seconds is not None:
                audio = audio[: int(seconds * SAMPLE_RATE)]
            transcript = exported.transcribe(audio, timestamps=timestamps)
            results.append(
                {
                    "device": "coreml",
                    "short_windows": short_windows,
                    "audio": audio_path,
                    **({"seconds": seconds} if seconds is not None else {}),
                    "timestamps": timestamps,
                    "language": transcript.language,
                    "text": transcript.text,
                    "segments": [dataclasses.asdict(s) for s in transcript.segments],
                }
            )
        del exported
    return {"cases": results}


def write_references(out: Path) -> None:
    """Rewrites `out/reference.json` from the package's models (no checkpoint needed)."""
    (out / "reference.json").write_text(json.dumps(reference_cases(out), indent=1) + "\n")


def terms(name: str) -> cpkg.Terms:
    """License terms of checkpoint `name`'s weights: MIT, as openai/whisper releases them."""
    return cpkg.Terms(
        license="MIT",
        text="MIT-OpenAI-Whisper.txt",
        attribution=f"OpenAI Whisper {name} (https://github.com/openai/whisper), Copyright (c) 2022 OpenAI, "
        "licensed under the MIT License.",
    )


def export(name: str, root: Path, compression: str = "pal6") -> Path:
    """Exports checkpoint `name` (e.g. `large-v3`) to `root/whisper-<name><suffix>`
    (`SUFFIX` of the weights' `compression`), verifies it against openai-whisper and writes
    `reference.json`."""
    import gc

    package_name = f"whisper-{name}{SUFFIX[compression]}"
    print(package_name)
    reference = rw.load(name)
    out = root / package_name
    start = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        buckets = audio_buckets(name)
        prompt = has_prompt_model(name, reference)
        models = convert_models(reference, Path(tmp), compression, buckets, prompt)
        config = {
            "sample_rate": SAMPLE_RATE,
            "chunk_samples": CHUNK_SAMPLES,
            "coreml_version": COREML_VERSION,
            "decoder_positions": DECODER_POSITIONS,
            **({"prompt_tokens": PROMPT_TOKENS, "prompt_samples": buckets[0]} if prompt else {}),
            "audio_buckets": list(buckets),
            "dims": dataclasses.asdict(reference.dims),
            **rw.decoding_config(reference),
        }
        assert DECODER_POSITIONS >= 4 + config["max_tokens"], "the caches can't hold a window"
        encoding = "multilingual" if reference.is_multilingual else "gpt2"
        manifest = cpkg.write(
            out,
            name=package_name,
            architecture="whisper",
            terms=terms(name),
            source=whisper._MODELS[name],
            config=config,
            vocabulary=("tiktoken", Path(whisper.__file__).parent / "assets" / f"{encoding}.tiktoken"),
            models=models,
        )
    seconds = round(time.perf_counter() - start, 1)
    del reference, models
    gc.collect()
    verify(out, name)
    write_references(out)
    size = cpkg.size(manifest) / 2**20
    print(f"  wrote {out} (Core ML models {size:.0f} MiB; converted in {seconds} s)")
    return out
