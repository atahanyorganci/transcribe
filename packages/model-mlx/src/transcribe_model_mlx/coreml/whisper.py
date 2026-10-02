"""OpenAI Whisper on Core ML: PyTorch modules for coremltools (built on openai-whisper's),
the export of Core ML packages, and `Whisper`, the Python twin of the Rust Core ML decoder.

The package (`docs/spec/whisper-package.md`, Core ML models) has three models:

* `frontend` (float32, CPU), one function per encoder window `audio_<samples>` (10, 20 and
  30 s): `audio [n] -> mel [1, n_mels, n / 160]`, `whisper.log_mel_spectrogram` with the
  STFT as a convolution with a windowed Fourier basis (like `models.whisper.log_mel`);
* `encoder` (float16, Neural Engine), the same functions: `mel -> (cross_k, cross_v)`
  `[n_text_layer, n / 320, n_text_state]` float16, the cross-attention keys and values of
  every decoder layer (short windows use the first positional embeddings);
* `decoder` (float16, int8 weights, Neural Engine), stateful: one token per call,
  `(token [1, 1] i32, offset [1] i32, cross_mask [1, 1, 1, n_audio_ctx] f16) -> logits
  [1, n_vocab] f16`, with the states `k_cache`, `v_cache` `[n_text_layer, n_text_ctx,
  n_text_state]` (written at `offset`) and `cross_k`, `cross_v` `[n_text_layer,
  n_audio_ctx, n_text_state]`, which the host fills from the encoder once per window.
  `cross_mask` is 0 for the window's frames and -10000 for the rest of the state.

Whisper's token suppression and timestamp rules (the MLX `sampler` graph) run on the host:
`sample` here, `whisper::coreml` in Rust.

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

from transcribe_model_mlx import paths
from transcribe_model_mlx.coreml import package as cpkg
from transcribe_model_mlx.decode import whisper as dw
from transcribe_model_mlx.export import whisper as mlx_export
from transcribe_model_mlx.models import whisper as wm

COREML_VERSION = 1
AUDIO_BUCKETS = wm.AUDIO_BUCKETS
# Checkpoints exported with the short encoder lengths (10 and 20 s) as well as 30 s
# (REC-0016): smaller models, given a window shorter than 30 s, often don't end the
# transcript and decode the same audio again until the token limit.
SHORT_WINDOW_CHECKPOINTS = ("large-v3", "large-v3-turbo")


def audio_buckets(name: str) -> tuple[int, ...]:
    """Encoder input lengths exported for checkpoint `name`."""
    return AUDIO_BUCKETS if name in SHORT_WINDOW_CHECKPOINTS else (wm.CHUNK_SAMPLES,)


ATTN_MASK = -10000.0
# `max_initial_timestamp` (1.0 s) in timestamp steps of 0.02 s, as the MLX sampler.
MAX_INITIAL_TIMESTAMP = 50


def function_name(samples: int) -> str:
    return f"audio_{samples}"


# PyTorch modules ---------------------------------------------------------------------------


class Frontend(torch.nn.Module):
    """`models.whisper.log_mel` with the STFT as a strided convolution."""

    def __init__(self, n_mels: int):
        super().__init__()
        window = torch.hann_window(wm.N_FFT, dtype=torch.float64)
        n = torch.arange(wm.N_FFT, dtype=torch.float64)
        k = torch.arange(wm.N_FFT // 2 + 1, dtype=torch.float64)[:, None]
        angle = 2 * math.pi * k * n / wm.N_FFT
        basis = torch.cat([torch.cos(angle) * window, -torch.sin(angle) * window])
        self.register_buffer("basis", basis.float()[:, None, :])
        assets = Path(whisper.__file__).parent / "assets"
        filters = np.load(assets / "mel_filters.npz")[f"mel_{n_mels}"]
        self.register_buffer("filters", torch.from_numpy(filters).float())

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        pad = wm.N_FFT // 2
        x = F.pad(audio[None, None], (pad, pad), mode="reflect")
        spectrum = F.conv1d(x, self.basis, stride=wm.HOP_LENGTH)[..., :-1]  # [1, 2B, T]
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
        self.ctx = d.n_text_ctx
        shape = (d.n_text_layer, d.n_text_ctx, d.n_text_state)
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
        write = (positions == offset).reshape(1, ctx, 1).to(x.dtype)
        mask = torch.where(positions <= offset, 0.0, ATTN_MASK).reshape(1, 1, 1, ctx)
        for i, block in enumerate(dec.blocks):
            h = block.attn_ln(x)
            q, k, v = block.attn.query(h), block.attn.key(h), block.attn.value(h)
            self.k_cache[i : i + 1] = self.k_cache[i : i + 1] * (1 - write) + k * write
            self.v_cache[i : i + 1] = self.v_cache[i : i + 1] * (1 - write) + v * write
            a = _attention(q, self.k_cache[i : i + 1], self.v_cache[i : i + 1], self.heads, self.d, mask)
            x = x + block.attn.out(a)
            q = block.cross_attn.query(block.cross_attn_ln(x))
            a = _attention(q, self.cross_k[i : i + 1], self.cross_v[i : i + 1], self.heads, self.d, cross_mask)
            x = x + block.cross_attn.out(a)
            x = x + block.mlp(block.mlp_ln(x))
        return dec.ln(x)[0] @ dec.token_embedding.weight.T  # [1, n_vocab]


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
# (`coreml.package.COMPRESSION`). The decoder reads all its weights for every token; on an
# M4's Neural Engine a large-v3 step takes 34 ms in float16 and 22 ms with int8. Not offered:
# 4-bit uniform palettes per 16 output channels (17.6 ms, but large-v3 transcribes JFK as
# "andSSSS…"), and int4 per block of 32 inputs (the Neural Engine fails to compile it).
# 6-bit palettes are the default (REC-0011): 20.7 ms per step.
SUFFIX = {"pal6": "", "int8": "-int8", "fp16": "-fp16"}


def convert_models(
    reference: whisper.Whisper, tmp: Path, compression: str = "pal6", buckets: tuple[int, ...] = AUDIO_BUCKETS
) -> list[cpkg.Model]:
    """The three models; `compression` applies to the encoder and the decoder."""
    d = reference.dims
    palettes = cpkg.KMeansPalettes(6)
    for p in reference.parameters():
        p.requires_grad_(False)
    frontends, encoders = {}, {}
    for samples in buckets:
        name = function_name(samples)
        frames = samples // wm.HOP_LENGTH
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
    cache = (d.n_text_layer, d.n_text_ctx, d.n_text_state)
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
    return [
        cpkg.Model("frontend", cpkg.save_multifunction(frontends, tmp / "frontend.mlpackage"), "cpu", names),
        cpkg.Model("encoder", cpkg.save_multifunction(encoders, tmp / "encoder.mlpackage"), "ane", names, description),
        cpkg.Model("decoder", decoder, "ane", compression=description),
    ]


# Host sampler ------------------------------------------------------------------------------


def _logsumexp(x: np.ndarray) -> float:
    m = float(np.max(x))
    if m == -math.inf:
        return -math.inf
    return m + math.log(float(np.sum(np.exp(x - m))))


@dataclasses.dataclass
class SamplerState:
    """Tokens sampled, the last and penultimate (-1 if none), the last timestamp (-1)."""

    n: int = 0
    last: int = -1
    penultimate: int = -1
    last_timestamp: int = -1


def sample(tokens: dict, logits: np.ndarray, bias: np.ndarray, timestamps: bool, s: SamplerState) -> tuple[int, float]:
    """Greedy choice of the next token and its log-probability: the rules of the MLX sampler
    graph (`models.whisper.sample`), computed in float64."""
    tb, eot = tokens["timestamp_begin"], tokens["eot"]
    scores = logits.astype(np.float64) + bias
    if timestamps:
        ids = np.arange(len(scores))
        is_timestamp = ids >= tb
        last_was = s.n >= 1 and s.last >= tb
        penultimate_was = s.n < 2 or s.penultimate >= tb
        masked = ids == tokens["no_timestamps"]
        if last_was and penultimate_was:
            masked |= is_timestamp
        if last_was and not penultimate_was:
            masked |= ids < eot
        if s.last_timestamp >= 0:
            lower = s.last_timestamp if last_was and not penultimate_was else s.last_timestamp + 1
            masked |= is_timestamp & (ids < lower)
        if s.n == 0:
            masked |= ~is_timestamp | (ids > tb + MAX_INITIAL_TIMESTAMP)
        scores[masked] = -np.inf
        logprobs = scores - _logsumexp(scores)
        if _logsumexp(logprobs[tb:]) > np.max(logprobs[:tb]):
            scores[:tb] = -np.inf
    token = int(np.argmax(scores))
    return token, float(scores[token] - _logsumexp(scores))


# Python twin of the Rust decoder -------------------------------------------------------


class Whisper(dw.Whisper):
    """A Whisper Core ML package: the decoding of `decode.whisper.Whisper` (windows,
    prompts, language detection, long-form segments) with Core ML models, one token per
    decoder call, and the sampler on the host. `encode` returns the window's cross-attention
    mask after writing its keys and values into the decoder's state."""

    def __init__(self, directory: Path, short_windows: bool = True, compute_units: dict[str, str] | None = None):
        self.directory = Path(directory)
        manifest = json.loads((self.directory / "manifest.json").read_text())
        self.name = manifest["name"]
        self.config = json.loads((self.directory / manifest["config"]["path"]).read_text())
        self.vocab = dw.Vocab(self.directory / manifest["vocabulary"]["path"])
        self.device = "coreml"
        self.short_windows = short_windows
        self.dims = self.config["dims"]
        self.tokens = self.config["tokens"]
        units = compute_units or {}
        self.buckets = self.config["audio_buckets"] if short_windows else [self.config["chunk_samples"]]
        self.frontends = {
            n: cpkg.load(directory, "frontend", function_name(n), units.get("frontend")) for n in self.buckets
        }
        self.encoders = {
            n: cpkg.load(directory, "encoder", function_name(n), units.get("encoder")) for n in self.buckets
        }
        self.decoder = cpkg.load(directory, "decoder", None, units.get("decoder"))
        self.state = self.decoder.make_state()
        vocab = self.dims["n_vocab"]
        self.suppress = np.zeros(vocab)
        self.suppress[self.config["suppress_tokens"]] = -np.inf
        self.suppress_first = self.suppress.copy()
        self.suppress_first[self.config["suppress_blank"]] = -np.inf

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

    def decode(self, cross, language, task, max_tokens, timestamps=False, margins=False) -> dw.Window:
        """Prompts token by token (detecting the language from the `<|startoftranscript|>`
        logits if `language` is None), then decodes greedily with `sample`."""
        sot = self.tokens["sot"]
        first = self.step(sot, 0, cross)
        if language is None and self.multilingual:
            language = self.best_language(first)
        language = language or "en"
        prompt = self.prompt(language, task, timestamps)
        logits = first
        for offset, token in enumerate(prompt[1:], 1):
            logits = self.step(token, offset, cross)
        window = dw.Window(language=language, tokens=[])
        e = np.exp(first.astype(np.float64) - first.max())
        window.no_speech_prob = float(e[self.tokens["no_speech"]] / e.sum())
        offset = len(prompt)
        max_tokens = min(max_tokens, self.dims["n_text_ctx"] - offset)
        state = SamplerState()
        while len(window.tokens) < max_tokens:
            bias = self.suppress_first if not window.tokens else self.suppress
            token, logprob = sample(self.tokens, logits, bias, timestamps, state)
            window.sum_logprob += logprob
            if margins:
                top2 = np.sort(logits.astype(np.float64) + bias)[-2:]
                window.margins.append(float(top2[1] - top2[0]))
            if token == self.tokens["eot"]:
                break
            window.tokens.append(token)
            state = SamplerState(
                state.n + 1,
                token,
                state.last,
                token if token >= self.tokens["timestamp_begin"] else state.last_timestamp,
            )
            if len(window.tokens) == max_tokens:
                break
            logits = self.step(token, offset, cross)
            offset += 1
        return window


# Export ----------------------------------------------------------------------------------


def pytorch_reference(name: str) -> dict:
    """openai-whisper (float32, CPU) on the reference clip: checks the PyTorch modules
    against it (log-mel, cross keys) and returns its transcripts without and with
    timestamps. Meant for a child process (`verify`)."""
    reference = whisper.load_model(name, device="cpu").float().eval()
    audio = whisper.pad_or_trim(mlx_export.reference_audio())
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

    from transcribe_model_mlx.eval import wer

    with multiprocessing.get_context("spawn").Pool(1) as pool:
        ref = pool.apply(pytorch_reference, (name,))
    print(
        f"  PyTorch modules vs whisper: log-mel max|Δ| {ref['mel_err']:.1e}, cross keys max|Δ|/max {ref['k_err']:.1e}"
    )
    assert ref["mel_err"] < 1e-3 and ref["k_err"] < 1e-4, "the PyTorch modules differ from openai-whisper"
    audio = whisper.pad_or_trim(mlx_export.reference_audio())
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
        assert error <= mlx_export.SANITY_WER, f"{label}: transcript differs from PyTorch's by {error:.1%} of words"


def reference_cases(out: Path) -> dict:
    """`reference.json`: transcripts by the Python twin (Core ML, the package's compute
    units): the reference clip without and with timestamps, with 30 s windows and, if the
    package has shorter encoder lengths, with short windows; the long-form clip with
    timestamps in the last of those modes (the default)."""
    root = paths.repo_root()
    results = []
    config = json.loads((out / "config.json").read_text())
    modes = (False, True) if len(config["audio_buckets"]) > 1 else (False,)
    for short_windows in modes:
        exported = Whisper(out, short_windows=short_windows)
        cases = [(mlx_export.REFERENCE_AUDIO, False), (mlx_export.REFERENCE_AUDIO, True)]
        if short_windows == modes[-1] and (root / mlx_export.LONG_AUDIO).exists():
            cases.append((mlx_export.LONG_AUDIO, True))
        for audio_path, timestamps in cases:
            from transcribe_model_mlx.export.parakeet import read_wav

            transcript = exported.transcribe(read_wav(root / audio_path), timestamps=timestamps)
            results.append(
                {
                    "device": "coreml",
                    "short_windows": short_windows,
                    "audio": audio_path,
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


def export(name: str, root: Path, compression: str = "pal6") -> Path:
    """Exports checkpoint `name` (e.g. `large-v3`) to `root/whisper-<name>-coreml<suffix>`
    (`SUFFIX` of the weights' `compression`), verifies it against openai-whisper and writes
    `reference.json`."""
    import gc

    package_name = f"whisper-{name}-coreml{SUFFIX[compression]}"
    print(package_name)
    reference = whisper.load_model(name, device="cpu").float().eval()
    out = root / package_name
    start = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        buckets = audio_buckets(name)
        models = convert_models(reference, Path(tmp), compression, buckets)
        config = {
            "sample_rate": wm.SAMPLE_RATE,
            "chunk_samples": wm.CHUNK_SAMPLES,
            "dtype": "float16",
            "coreml_version": COREML_VERSION,
            "audio_buckets": list(buckets),
            "dims": dataclasses.asdict(reference.dims),
            **mlx_export.decoding_config(reference),
        }
        encoding = "multilingual" if reference.is_multilingual else "gpt2"
        manifest = cpkg.write(
            out,
            name=package_name,
            architecture="whisper",
            license="MIT",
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
    size = sum(f["bytes"] for m in manifest["coreml"]["models"].values() for f in m["files"]) / 2**20
    print(f"  wrote {out} (Core ML models {size:.0f} MiB; converted in {seconds} s)")
    return out
