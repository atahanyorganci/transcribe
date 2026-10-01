"""Exports OpenAI Whisper checkpoints as model packages for `transcribe-model-darwin`.

For each checkpoint writes the package (`docs/model-format.md`) `models/whisper-<name>/`:

    manifest.json         package identity, files, sizes and SHA-256
    config.json           dimensions, special tokens, languages, decoding rules
    vocab.tiktoken        byte-level BPE vocabulary (`<base64 bytes> <rank>` per line)
    weights.safetensors   checkpoint tensors (float32) and the mel filter bank
    graphs/mlx-<major.minor>/<device>/encoder.mlxfn   audio [480000] f32 -> cross_k, cross_v
    graphs/mlx-<major.minor>/<device>/decoder.mlxfn   one decoder step with a preallocated KV cache

plus `reference.json` (not part of the package): the expected greedy transcript of
testdata/jfk.wav. The exported graphs are verified against the PyTorch reference
implementation: log-mel and encoder outputs, language detection, and a greedy decode that
mirrors the Rust decoder must reproduce `whisper.decode` token for token. Graphs are exported
per device because an `.mlxfn` records the stream (GPU/CPU) its graph runs on.

Usage: transcribe-export whisper tiny.en tiny [--device gpu,cpu] [--out models]
"""

from __future__ import annotations

import dataclasses
import json
import time
import urllib.request
import wave
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch
import whisper

from transcribe_model_mlx import package, paths
from transcribe_model_mlx.decode.whisper import Whisper
from transcribe_model_mlx.models import whisper as wm

JFK_URL = "https://github.com/openai/whisper/raw/main/tests/jfk.flac"
REFERENCE_AUDIO = "testdata/jfk.wav"  # relative to the repository root


def load_checkpoint(name: str) -> tuple[whisper.Whisper, wm.Model]:
    """Loads an OpenAI checkpoint; returns the PyTorch model (reference) and the MLX model."""
    reference = whisper.load_model(name, device="cpu").float().eval()
    weights = {}
    for key, value in reference.state_dict().items():
        array = value.detach().numpy()
        if key.endswith(("conv1.weight", "conv2.weight")):
            array = np.ascontiguousarray(array.transpose(0, 2, 1))  # [out, in, k] -> [out, k, in]
        weights[key] = mx.array(array)
    weights["encoder.positional_embedding"] = mx.array(reference.encoder.positional_embedding.numpy())
    assets = Path(whisper.__file__).parent / "assets"
    weights["frontend.mel_filters"] = mx.array(np.load(assets / "mel_filters.npz")[f"mel_{reference.dims.n_mels}"])
    model = wm.Model(wm.Dims(**dataclasses.asdict(reference.dims)), weights)
    mx.eval(model.weights)
    return reference, model


def reference_audio() -> np.ndarray:
    """testdata/jfk.wav (16 kHz mono int16, as `whisper.load_audio` decodes it); downloaded
    and converted on first use."""
    wav = paths.repo_root() / REFERENCE_AUDIO
    if not wav.exists():
        wav.parent.mkdir(parents=True, exist_ok=True)
        flac = wav.with_suffix(".flac")
        with urllib.request.urlopen(JFK_URL) as response:
            flac.write_bytes(response.read())
        samples = whisper.load_audio(str(flac))  # int16 / 32768 via ffmpeg
        pcm = np.round(samples * 32768.0).astype("<i2")
        with wave.open(str(wav), "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(wm.SAMPLE_RATE)
            out.writeframes(pcm.tobytes())
        flac.unlink()
    with wave.open(str(wav), "rb") as file:
        pcm = np.frombuffer(file.readframes(file.getnframes()), dtype="<i2")
    return pcm.astype(np.float32) / 32768.0


def decoding_config(reference: whisper.Whisper) -> dict:
    """Special tokens and the token suppression rules of `whisper.decode` (greedy, no timestamps)."""
    multilingual = reference.is_multilingual
    tokenizer = whisper.tokenizer.get_tokenizer(
        multilingual, num_languages=reference.num_languages, language="en", task="transcribe"
    )
    options = whisper.DecodingOptions(language="en", without_timestamps=True, fp16=False)
    task = whisper.decoding.DecodingTask(reference, options)
    languages = dict(zip(tokenizer.all_language_codes, tokenizer.all_language_tokens, strict=True))
    return {
        "multilingual": multilingual,
        "tokens": {
            "eot": tokenizer.eot,
            "sot": tokenizer.sot,
            "transcribe": tokenizer.transcribe,
            "translate": tokenizer.translate,
            "no_timestamps": tokenizer.no_timestamps,
            "no_speech": tokenizer.no_speech,
            "sot_prev": tokenizer.sot_prev,
            "sot_lm": tokenizer.sot_lm,
            "timestamp_begin": tokenizer.timestamp_begin,
        },
        "languages": languages if multilingual else {"en": languages["en"]},
        # SuppressTokens ("-1": non-speech symbols + special tokens) at every step and
        # SuppressBlank (" " and EOT) at the first sampled step.
        "suppress_tokens": [int(t) for t in task._get_suppress_tokens()],
        "suppress_blank": tokenizer.encode(" ") + [tokenizer.eot],
        "max_tokens": reference.dims.n_text_ctx // 2,
    }


# Encoder outputs must match PyTorch within this fraction of their largest magnitude.
ENCODER_RTOL = 1e-3
# Logit margin below which the top two tokens count as tied: a differing token there is
# float32 rounding, not a bug.
NEAR_TIE = 1e-3


def verify(out: Path, reference: whisper.Whisper, model: wm.Model) -> dict:
    """Checks the exported GPU graphs against PyTorch: log-mel, encoder output, language
    detection and the greedy transcript of the reference clip (token for token). Returns the
    `reference.json` contents: the transcript of the exported graphs, which Rust must match."""
    audio = whisper.pad_or_trim(reference_audio())
    mx.set_default_device(mx.gpu)
    exported = Whisper(out, "gpu")

    mel_ref = whisper.log_mel_spectrogram(torch.from_numpy(audio), n_mels=model.dims.n_mels)
    mel = np.array(wm.log_mel(model, model.weights, mx.array(audio)))[0].T
    mel_err = float(np.abs(mel - mel_ref.numpy()).max())

    with torch.inference_mode():
        features = reference.encoder(mel_ref[None])
        k_ref = torch.stack([b.cross_attn.key(features) for b in reference.decoder.blocks]).numpy()
    cross_k, _ = exported.encode(audio)
    enc_err = float(np.abs(np.array(cross_k) - k_ref).max() / np.abs(k_ref).max())

    window = exported.decode_window(audio, margins=True)
    expected = whisper.decode(
        reference, mel_ref, whisper.DecodingOptions(language="en", without_timestamps=True, fp16=False)
    )
    text = exported.vocab.decode(window.tokens).strip()
    print(f"  log-mel max|Δ| {mel_err:.1e}, encoder max|Δ|/max {enc_err:.1e}, language {window.language}")
    print(f"  mlx:     {text!r}\n  whisper: {expected.text!r}")
    assert mel_err < 1e-3, f"log-mel differs by {mel_err}"
    assert enc_err < ENCODER_RTOL, f"encoder output differs by {enc_err} of its range"
    assert window.language == "en", window.language
    if window.tokens != list(expected.tokens):
        step = next(
            (i for i, (a, b) in enumerate(zip(window.tokens, expected.tokens, strict=False)) if a != b),
            min(len(window.tokens), len(expected.tokens)),
        )
        margin = window.margins[step]
        assert margin < NEAR_TIE, (
            f"token {step} differs (mlx {window.tokens[step : step + 3]}, whisper "
            f"{list(expected.tokens[step : step + 3])}) with logit margin {margin:.2e}"
        )
        print(f"  near-tie at token {step} (logit margin {margin:.1e}): transcripts diverge from there")
    return {"audio": REFERENCE_AUDIO, "language": window.language, "text": text, "tokens": window.tokens}


def export(name: str, devices: list[str], root: Path) -> Path:
    """Exports checkpoint `name` (e.g. `tiny.en`) to `root/whisper-<name>` and verifies it."""
    print(f"whisper {name}")
    reference, model = load_checkpoint(name)
    out = root / f"whisper-{name}"
    decoding = decoding_config(reference)
    config = {
        "sample_rate": wm.SAMPLE_RATE,
        "chunk_samples": wm.CHUNK_SAMPLES,
        "dims": dataclasses.asdict(model.dims),
        **decoding,
    }
    encoder_args, decoder_args = wm.example_inputs(model)
    encoding = "multilingual" if reference.is_multilingual else "gpt2"
    t = time.perf_counter()
    manifest = package.write(
        out,
        name=f"whisper-{name}",
        architecture="whisper",
        license="MIT",
        source=whisper._MODELS[name],
        config=config,
        vocabulary=("tiktoken", Path(whisper.__file__).parent / "assets" / f"{encoding}.tiktoken"),
        weights=model.weights,
        graphs=[
            package.Graph("encoder", model.encoder_fn(), encoder_args),
            package.Graph("decoder", model.decoder_fn(), decoder_args),
        ],
        devices=devices,
    )
    seconds = round(time.perf_counter() - t, 2)

    if "gpu" in devices:
        result = verify(out, reference, model)
        (out / "reference.json").write_text(json.dumps(result, indent=2) + "\n")
    weights = sum(f["bytes"] for f in manifest["weights"]["files"]) / 2**20
    graphs = sum(f["bytes"] for g in manifest["graphs"] for f in g["files"].values()) / 2**10
    print(f"  wrote {out} (weights {weights:.0f} MiB, graphs {graphs:.0f} KiB; {seconds} s)")
    return out
