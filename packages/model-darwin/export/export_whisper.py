"""Export OpenAI Whisper checkpoints for `transcribe-model-darwin`.

For each model writes `models/whisper-<name>/`:

    config.json           dimensions, special tokens, languages, decoding rules
    vocab.tiktoken        byte-level BPE vocabulary (`<base64 bytes> <rank>` per line)
    <device>/encoder.mlxfn   audio [480000] f32 -> cross_k, cross_v
    <device>/decoder.mlxfn   one decoder step with a preallocated KV cache
    reference.json        expected greedy transcript of testdata/jfk.wav

and verifies the exported graphs against the PyTorch reference implementation: log-mel and
encoder outputs, language detection, and a greedy decode that mirrors the Rust decoder must
reproduce `whisper.decode` token for token. Exports are per device because an `.mlxfn`
records the stream (GPU/CPU) its graph runs on.

Usage: uv run export_whisper.py tiny.en tiny [--device gpu,cpu] [--out ../models]
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
import urllib.request
import wave
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch
import whisper

import whisper_mlx as wm

PACKAGE = Path(__file__).resolve().parents[1]
TESTDATA = PACKAGE / "testdata"
JFK_URL = "https://github.com/openai/whisper/raw/main/tests/jfk.flac"
FORMAT = 1


def reference_audio() -> np.ndarray:
    """testdata/jfk.wav (16 kHz mono int16, as `whisper.load_audio` decodes it)."""
    wav = TESTDATA / "jfk.wav"
    if not wav.exists():
        TESTDATA.mkdir(parents=True, exist_ok=True)
        flac = TESTDATA / "jfk.flac"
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
    languages = dict(zip(tokenizer.all_language_codes, tokenizer.all_language_tokens))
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
    }, tokenizer


def prompt(config: dict, language: str) -> list[int]:
    t = config["tokens"]
    if not config["multilingual"]:
        return [t["sot"], t["no_timestamps"]]
    return [t["sot"], config["languages"][language], t["transcribe"], t["no_timestamps"]]


def greedy(encoder, decoder, dims, config: dict, audio: np.ndarray) -> tuple[str, list[int]]:
    """Mirror of the Rust decoder (`src/whisper/mod.rs`): language, prompt, greedy steps."""
    cross = encoder(mx.array(audio))
    cache_shape = (dims.n_text_layer, 1, dims.n_text_ctx, dims.n_text_state)

    def step(token: int, offset: int, cache):
        return decoder(mx.array([[token]], dtype=mx.int32), mx.array([offset], dtype=mx.int32), *cache, *cross)

    zeros = (mx.zeros(cache_shape), mx.zeros(cache_shape))
    language = "en"
    if config["multilingual"]:
        logits = np.array(step(config["tokens"]["sot"], 0, zeros)[0])[0, -1]
        language = max(config["languages"], key=lambda code: logits[config["languages"][code]])

    vocab = dims.n_vocab
    suppress = np.zeros(vocab, np.float32)
    suppress[config["suppress_tokens"]] = -np.inf
    first = suppress.copy()
    first[config["suppress_blank"]] = -np.inf
    suppress, first = mx.array(suppress), mx.array(first)

    tokens_in = prompt(config, language)
    cache = zeros
    for offset, token in enumerate(tokens_in):
        logits, *cache = step(token, offset, cache)
    generated = []
    offset = len(tokens_in)
    while len(generated) < config["max_tokens"]:
        token = int(mx.argmax(logits[0, -1] + (first if not generated else suppress)).item())
        if token == config["tokens"]["eot"]:
            break
        generated.append(token)
        logits, *cache = step(token, offset, cache)
        offset += 1
    return language, generated


def verify(out: Path, reference: whisper.Whisper, model: wm.Model, config: dict, tokenizer) -> dict:
    audio = whisper.pad_or_trim(reference_audio())
    mx.set_default_device(mx.gpu)
    encoder = mx.import_function(str(out / "gpu" / "encoder.mlxfn"))
    decoder = mx.import_function(str(out / "gpu" / "decoder.mlxfn"))

    mel_ref = whisper.log_mel_spectrogram(torch.from_numpy(audio), n_mels=model.dims.n_mels)
    mel = np.array(wm.log_mel(model, mx.array(audio)))[0].T
    mel_err = float(np.abs(mel - mel_ref.numpy()).max())

    with torch.inference_mode():
        features = reference.encoder(mel_ref[None])
        k_ref = torch.stack([b.cross_attn.key(features) for b in reference.decoder.blocks]).numpy()
    cross_k, _ = encoder(mx.array(audio))
    enc_err = float(np.abs(np.array(cross_k) - k_ref).max())

    language, tokens = greedy(encoder, decoder, model.dims, config, audio)
    expected = whisper.decode(
        reference, mel_ref, whisper.DecodingOptions(language="en", without_timestamps=True, fp16=False)
    )
    text = tokenizer.decode(tokens).strip()
    print(f"  log-mel max|Δ| {mel_err:.1e}, encoder max|Δ| {enc_err:.1e}, language {language}")
    print(f"  mlx:     {text!r}\n  whisper: {expected.text!r}")
    assert mel_err < 1e-3 and enc_err < 5e-2, (mel_err, enc_err)
    assert language == "en", language
    assert tokens == list(expected.tokens), (tokens, expected.tokens)
    return {"audio": "testdata/jfk.wav", "language": language, "text": text, "tokens": tokens}


def export(name: str, devices: list[str], root: Path) -> None:
    print(f"whisper {name}")
    reference, model = wm.load(name)
    out = root / f"whisper-{name}"
    shutil.rmtree(out, ignore_errors=True)
    config_extra, tokenizer = decoding_config(reference)

    seconds = {}
    for device in devices:
        mx.set_default_device(mx.gpu if device == "gpu" else mx.cpu)
        (out / device).mkdir(parents=True)
        encoder_args, decoder_args = wm.example_inputs(model)
        for graph, fn, args in [("encoder", model.encoder_fn(), encoder_args), ("decoder", model.decoder_fn(), decoder_args)]:
            t = time.perf_counter()
            mx.export_function(str(out / device / f"{graph}.mlxfn"), fn, *args)
            seconds[f"{device}/{graph}"] = round(time.perf_counter() - t, 2)

    encoding = "multilingual" if reference.is_multilingual else "gpt2"
    assets = Path(whisper.__file__).parent / "assets"
    shutil.copy(assets / f"{encoding}.tiktoken", out / "vocab.tiktoken")
    d = model.dims
    config = {
        "format": FORMAT,
        "architecture": "whisper",
        "name": f"whisper-{name}",
        "mlx_version": mx.__version__,
        "devices": devices,
        "sample_rate": wm.SAMPLE_RATE,
        "chunk_samples": wm.CHUNK_SAMPLES,
        "dims": {k: getattr(d, k) for k in d.__dataclass_fields__},
        **config_extra,
    }
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    if "gpu" in devices:
        result = verify(out, reference, model, config, tokenizer)
        (out / "reference.json").write_text(json.dumps(result, indent=2) + "\n")
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 2**20
    print(f"  wrote {out} ({size:.0f} MiB; export {seconds})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+", help="Whisper checkpoint names, e.g. tiny.en tiny base.en")
    parser.add_argument("--device", default="gpu,cpu")
    parser.add_argument("--out", type=Path, default=PACKAGE / "models")
    args = parser.parse_args()
    for name in args.models:
        export(name, args.device.split(","), args.out)


if __name__ == "__main__":
    main()
