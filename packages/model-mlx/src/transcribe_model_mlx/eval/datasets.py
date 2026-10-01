"""Evaluation sets, downloaded to the repository's `testdata/` (gitignored) on first use.

- `librispeech-20`: 20 utterances of LibriSpeech test-clean, sampled with a fixed seed.
- `librispeech-long`: one chapter's utterances joined into a single clip of at least a
  minute (three decoding windows), for long-form decoding (written to
  `testdata/librispeech-long.{wav,json}`).

Sets are sized so that every evaluation run finishes within 10 minutes, the largest model
on the CPU reference included.
"""

from __future__ import annotations

import json
import random
import shutil
import tarfile
import tempfile
import urllib.request
import wave
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from transcribe_model_mlx import paths

SAMPLE_RATE = 16_000
LIBRISPEECH_URL = "https://www.openslr.org/resources/12/{split}.tar.gz"
# Silence inserted between joined utterances of the long-form clip.
LONG_GAP_SECONDS = 0.3


@dataclass
class Utterance:
    id: str
    text: str
    path: Path
    language: str = "en"

    def samples(self) -> np.ndarray:
        """16 kHz mono float32 samples."""
        if self.path.suffix == ".wav":
            with wave.open(str(self.path), "rb") as file:
                assert file.getframerate() == SAMPLE_RATE and file.getnchannels() == 1
                pcm = np.frombuffer(file.readframes(file.getnframes()), dtype="<i2")
            return pcm.astype(np.float32) / 32768.0
        import soundfile

        data, rate = soundfile.read(self.path, dtype="float32")
        assert rate == SAMPLE_RATE and data.ndim == 1, (self.path, rate, data.shape)
        return data


def testdata() -> Path:
    return paths.repo_root() / "testdata"


def _download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {url}")
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as tmp:
        with urllib.request.urlopen(url) as response:
            shutil.copyfileobj(response, tmp)
    Path(tmp.name).rename(destination)


def librispeech(split: str = "test-clean") -> list[Utterance]:
    """Every utterance of a LibriSpeech split, sorted by id."""
    root = testdata() / "librispeech"
    directory = root / "LibriSpeech" / split
    if not directory.is_dir():
        archive = root / f"{split}.tar.gz"
        if not archive.exists():
            _download(LIBRISPEECH_URL.format(split=split), archive)
        with tarfile.open(archive) as tar:
            tar.extractall(root, filter="data")
        archive.unlink()
    utterances = []
    for transcript in sorted(directory.glob("*/*/*.trans.txt")):
        for line in transcript.read_text().splitlines():
            uid, text = line.split(" ", 1)
            utterances.append(Utterance(uid, text, transcript.parent / f"{uid}.flac"))
    return sorted(utterances, key=lambda u: u.id)


def sample(utterances: list[Utterance], n: int, seed: int = 0) -> list[Utterance]:
    """`n` utterances chosen with a fixed seed, in id order."""
    return sorted(random.Random(seed).sample(utterances, n), key=lambda u: u.id)


@dataclass
class LongForm:
    """A long clip joined from consecutive utterances, with their positions."""

    utterance: Utterance
    # (id, start s, end s, text) of every joined utterance.
    parts: list[tuple[str, float, float, str]]


def librispeech_long(min_seconds: float = 60.0) -> LongForm:
    """The first chapter of test-clean with enough speech, joined in reading order."""
    wav, meta = testdata() / "librispeech-long.wav", testdata() / "librispeech-long.json"
    if not (wav.exists() and meta.exists()):
        chapters: dict[str, list[Utterance]] = {}
        for u in librispeech("test-clean"):
            chapters.setdefault(u.id.rsplit("-", 1)[0], []).append(u)
        gap = np.zeros(int(LONG_GAP_SECONDS * SAMPLE_RATE), np.float32)
        for chapter in sorted(chapters):
            pieces, parts, position = [], [], 0
            for u in chapters[chapter]:
                samples = u.samples()
                parts.append((u.id, position / SAMPLE_RATE, (position + len(samples)) / SAMPLE_RATE, u.text))
                pieces += [samples, gap]
                position += len(samples) + len(gap)
                if position >= min_seconds * SAMPLE_RATE:
                    break
            if position >= min_seconds * SAMPLE_RATE:
                break
        else:
            raise RuntimeError(f"no chapter has {min_seconds} s of speech")
        audio = np.concatenate(pieces[:-1])
        pcm = np.clip(np.round(audio * 32768.0), -32768, 32767).astype("<i2")
        with wave.open(str(wav), "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(SAMPLE_RATE)
            out.writeframes(pcm.tobytes())
        meta.write_text(json.dumps({"chapter": chapter, "parts": parts}, indent=2) + "\n")
    info = json.loads(meta.read_text())
    parts = [tuple(p) for p in info["parts"]]
    text = " ".join(p[3] for p in parts)
    return LongForm(Utterance(f"long-{info['chapter']}", text, wav), parts)


SETS: dict[str, Callable[[], list[Utterance]]] = {
    "librispeech-20": lambda: sample(librispeech("test-clean"), 20),
    "librispeech-long": lambda: [librispeech_long().utterance],
}
