"""Transcribes an evaluation set with an exported package (through the Python twin of the
Rust decoder) or with openai-whisper itself, and scores the transcripts."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

from transcribe_model_mlx.decode.whisper import Whisper
from transcribe_model_mlx.eval import wer
from transcribe_model_mlx.eval.datasets import SAMPLE_RATE, Utterance


@dataclass
class Result:
    id: str
    reference: str
    hypothesis: str
    audio_seconds: float
    seconds: float
    tokens: int
    errors: wer.Errors = field(default_factory=wer.Errors)


@dataclass
class Run:
    name: str
    device: str
    results: list[Result]

    @property
    def errors(self) -> wer.Errors:
        return wer.total([r.errors for r in self.results])

    @property
    def audio_seconds(self) -> float:
        return sum(r.audio_seconds for r in self.results)

    @property
    def seconds(self) -> float:
        return sum(r.seconds for r in self.results)

    def summary(self) -> dict:
        e = self.errors
        tokens = sum(r.tokens for r in self.results)
        return {
            "name": self.name,
            "device": self.device,
            "utterances": len(self.results),
            "audio_seconds": round(self.audio_seconds, 2),
            "seconds": round(self.seconds, 3),
            "wer": round(e.wer, 5),
            "words": e.words,
            "substitutions": e.substitutions,
            "deletions": e.deletions,
            "insertions": e.insertions,
            "real_time_factor": round(self.seconds / self.audio_seconds, 5) if self.audio_seconds else None,
            "tokens_per_second": round(tokens / self.seconds, 1) if self.seconds else None,
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {"summary": self.summary(), "results": [asdict(r) for r in self.results]}
        path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")


def _score(results: list[Result], language: str) -> None:
    normalize = wer.normalizer(language)
    for r in results:
        r.errors = wer.errors(normalize(r.reference), normalize(r.hypothesis))


def checkpoint_of(directory: Path) -> str:
    """The OpenAI checkpoint a Whisper package was exported from (`tiny.en`, `large-v3`, …)."""
    manifest = json.loads((Path(directory) / "manifest.json").read_text())
    return Path(urlparse(manifest["source"]).path).stem


def run_package(
    directory: Path, utterances: list[Utterance], device: str = "gpu", language: str | None = "en", **options
) -> Run:
    """Transcribes every utterance with the package's graphs (`decode.whisper.Whisper`)."""
    model = Whisper(directory, device)
    model.decode_window(np.zeros(SAMPLE_RATE, np.float32), "en")  # warm-up
    results = []
    for u in utterances:
        audio = u.samples()
        start = time.perf_counter()
        transcript = model.transcribe(audio, language=language, **options)
        seconds = time.perf_counter() - start
        tokens = sum(len(s.tokens) for s in transcript.segments)
        results.append(Result(u.id, u.text, transcript.text, len(audio) / SAMPLE_RATE, seconds, tokens))
    _score(results, language or "en")
    return Run(model.name, device, results)


def run_reference(checkpoint: str, utterances: list[Utterance], device: str = "cpu", language: str = "en") -> Run:
    """Transcribes every utterance with openai-whisper in float32, greedy and without
    timestamps, in the same fixed 30 s windows as the package decoder."""
    import torch
    import whisper

    model = whisper.load_model(checkpoint, device=device).float().eval()
    options = whisper.DecodingOptions(language=language, without_timestamps=True, fp16=False)
    results = []
    for u in utterances:
        audio = u.samples()
        start = time.perf_counter()
        texts, tokens = [], 0
        for offset in range(0, len(audio), whisper.audio.N_SAMPLES):
            window = whisper.pad_or_trim(torch.from_numpy(audio[offset : offset + whisper.audio.N_SAMPLES]))
            mel = whisper.log_mel_spectrogram(window, n_mels=model.dims.n_mels).to(device)
            with torch.inference_mode():
                result = whisper.decode(model, mel, options)
            texts.append(result.text.strip())
            tokens += len(result.tokens)
        seconds = time.perf_counter() - start
        text = " ".join(t for t in texts if t)
        results.append(Result(u.id, u.text, text, len(audio) / SAMPLE_RATE, seconds, tokens))
    _score(results, language)
    return Run(f"openai/{checkpoint}", device, results)
