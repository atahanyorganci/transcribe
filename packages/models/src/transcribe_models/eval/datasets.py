"""Evaluation sets, downloaded to the repository's `testdata/` (gitignored) on first use.

- `librispeech-20`: 20 utterances of LibriSpeech test-clean, sampled with a fixed seed.
- `librispeech-long`: one chapter's utterances joined into a single clip of at least a
  minute (three decoding windows), for long-form decoding (written to
  `testdata/librispeech-long.{wav,json}`).
- `dictation`: the `librispeech-20` utterances (2–29 s, median 8.7 s) written as 16-bit WAV
  files to `testdata/dictation/`, which the Rust benchmark (`examples/bench`) reads as
  dictation-length clips.
- `fleurs-<language>` (`de`, `es`, `fr`): 10 utterances of Google's FLEURS test split
  (read Wikipedia sentences, CC-BY-4.0), sampled with a fixed seed; only the sampled files
  are kept from the streamed archive. Evaluate with `--language <language>`.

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

from transcribe_models import paths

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
            try:
                with wave.open(str(self.path), "rb") as file:
                    assert file.getframerate() == SAMPLE_RATE and file.getnchannels() == 1
                    pcm = np.frombuffer(file.readframes(file.getnframes()), dtype="<i2")
                return pcm.astype(np.float32) / 32768.0
            except wave.Error:
                pass  # not 16-bit PCM (FLEURS: float32)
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
        write_wav(wav, np.concatenate(pieces[:-1]))
        meta.write_text(json.dumps({"chapter": chapter, "parts": parts}, indent=2) + "\n")
    info = json.loads(meta.read_text())
    parts = [tuple(p) for p in info["parts"]]
    text = " ".join(p[3] for p in parts)
    return LongForm(Utterance(f"long-{info['chapter']}", text, wav), parts)


def write_wav(path: Path, audio: np.ndarray) -> None:
    """Writes float samples in [-1, 1] as a 16 kHz mono 16-bit WAV file."""
    pcm = np.clip(np.round(audio * 32768.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(SAMPLE_RATE)
        out.writeframes(pcm.tobytes())


def dictation() -> list[Utterance]:
    """The `librispeech-20` utterances as WAV files in `testdata/dictation/` (written on first
    use), named by utterance id."""
    directory = testdata() / "dictation"
    utterances = []
    for u in sample(librispeech("test-clean"), 20):
        wav = directory / f"{u.id}.wav"
        if not wav.exists():
            directory.mkdir(parents=True, exist_ok=True)
            write_wav(wav, u.samples())
        utterances.append(Utterance(u.id, u.text, wav))
    return utterances


FLEURS_URL = "https://huggingface.co/datasets/google/fleurs/resolve/main/data/{config}/{file}"
FLEURS_CONFIGS = {"de": "de_de", "es": "es_419", "fr": "fr_fr", "ja": "ja_jp"}


def fleurs(language: str, n: int = 10, seed: int = 0) -> list[Utterance]:
    """`n` utterances of FLEURS' test split for `language`, chosen with a fixed seed. The
    references are the raw transcriptions (case and punctuation kept)."""
    config = FLEURS_CONFIGS[language]
    directory = testdata() / "fleurs" / config
    tsv = directory / "test.tsv"
    if not tsv.exists():
        _download(FLEURS_URL.format(config=config, file="test.tsv"), tsv)
    rows = {}
    for line in tsv.read_text(encoding="utf-8").splitlines():
        fields = line.split("\t")
        rows.setdefault(fields[1], fields[2])  # file name -> raw transcription (first take)
    chosen = sorted(random.Random(seed).sample(sorted(rows), n))
    missing = {name for name in chosen if not (directory / name).exists()}
    if missing:
        url = FLEURS_URL.format(config=config, file="audio/test.tar.gz")
        print(f"streaming {url} for {len(missing)} files")
        with urllib.request.urlopen(url) as response, tarfile.open(fileobj=response, mode="r|gz") as tar:
            for member in tar:
                name = Path(member.name).name
                if name in missing and member.isfile():
                    (directory / name).write_bytes(tar.extractfile(member).read())
                    missing.discard(name)
                    if not missing:
                        break
    return [Utterance(f"{config}-{Path(name).stem}", rows[name], directory / name, language) for name in chosen]


SETS: dict[str, Callable[[], list[Utterance]]] = {
    "librispeech-20": lambda: sample(librispeech("test-clean"), 20),
    "librispeech-long": lambda: [librispeech_long().utterance],
    "dictation": dictation,
    **{f"fleurs-{language}": (lambda language=language: fleurs(language)) for language in FLEURS_CONFIGS},
}


def language_of(set_name: str) -> str:
    """The spoken language of a set (LibriSpeech is English), for scoring."""
    return set_name.removeprefix("fleurs-") if set_name.startswith("fleurs-") else "en"
