"""The reference implementations the exports are checked against (openai-whisper, NVIDIA
NeMo), their checkpoints, and the test audio shared by the exporters, the evaluation and
the Rust tests (`<repo>/testdata/`)."""

from __future__ import annotations

import urllib.request
import wave
from pathlib import Path

import numpy as np

from transcribe_models import paths

SAMPLE_RATE = 16_000
JFK_URL = "https://github.com/openai/whisper/raw/main/tests/jfk.flac"
# Relative to the repository root.
REFERENCE_AUDIO = "testdata/jfk.wav"
LONG_AUDIO = "testdata/librispeech-long.wav"  # written by `transcribe-eval --set librispeech-long`
# A package's transcript of the test audio may differ from the reference's by at most this
# word error rate (a sanity check; accuracy is measured with `transcribe-eval`).
SANITY_WER = 0.1


def read_wav(path: Path) -> np.ndarray:
    """16 kHz mono 16-bit PCM as float32."""
    with wave.open(str(path), "rb") as file:
        assert file.getframerate() == SAMPLE_RATE and file.getnchannels() == 1
        pcm = np.frombuffer(file.readframes(file.getnframes()), dtype="<i2")
    return pcm.astype(np.float32) / 32768.0


def reference_audio() -> np.ndarray:
    """testdata/jfk.wav (16 kHz mono int16, as `whisper.load_audio` decodes it); downloaded
    and converted on first use (needs openai-whisper and ffmpeg)."""
    wav = paths.repo_root() / REFERENCE_AUDIO
    if not wav.exists():
        import whisper

        wav.parent.mkdir(parents=True, exist_ok=True)
        flac = wav.with_suffix(".flac")
        with urllib.request.urlopen(JFK_URL) as response:
            flac.write_bytes(response.read())
        samples = whisper.load_audio(str(flac))  # int16 / 32768 via ffmpeg
        pcm = np.round(samples * 32768.0).astype("<i2")
        with wave.open(str(wav), "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(SAMPLE_RATE)
            out.writeframes(pcm.tobytes())
        flac.unlink()
    return read_wav(wav)
