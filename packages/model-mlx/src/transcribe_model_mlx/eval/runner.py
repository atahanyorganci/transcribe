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
    # (start, end) of every segment, in seconds.
    segments: list[tuple[float, float]] = field(default_factory=list)


@dataclass
class Run:
    name: str
    device: str
    results: list[Result]
    timestamps: bool = False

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
            "timestamps": self.timestamps,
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


def architecture_of(directory: Path) -> str:
    return json.loads((Path(directory) / "manifest.json").read_text())["architecture"]


def checkpoint_of(directory: Path) -> str:
    """The checkpoint a package was exported from: OpenAI Whisper (`tiny.en`, `large-v3`, …)
    or Parakeet (`parakeet-tdt-0.6b-v2`, …)."""
    manifest = json.loads((Path(directory) / "manifest.json").read_text())
    return Path(urlparse(manifest["source"]).path).stem


def run_package(
    directory: Path,
    utterances: list[Utterance],
    device: str = "gpu",
    language: str | None = "en",
    timestamps: bool = False,
    short_windows: bool = False,
) -> Run:
    """Transcribes every utterance with the package's graphs: Whisper (`decode.whisper`) in
    fixed 30 s windows or by long-form decoding with `timestamps`; Parakeet
    (`decode.parakeet`, GPU only; `short_windows` doesn't apply). Core ML packages run
    through the twins in `coreml` on their recorded compute units (`device` is `coreml`)."""
    from transcribe_model_mlx.coreml import package as coreml_package

    if coreml_package.is_coreml(directory):
        device = "coreml"
        if architecture_of(directory) == "parakeet-tdt":
            from transcribe_model_mlx.coreml.parakeet import Parakeet as CoreMLParakeet

            model = CoreMLParakeet(directory)
            model.transcribe(np.zeros(SAMPLE_RATE, np.float32))  # warm-up
            short_windows = False
        else:
            from transcribe_model_mlx.coreml.whisper import Whisper as CoreMLWhisper

            model = CoreMLWhisper(directory, short_windows=short_windows)
            model.decode_window(np.zeros(SAMPLE_RATE, np.float32), "en")  # warm-up
    elif architecture_of(directory) == "parakeet-tdt":
        from transcribe_model_mlx.decode.parakeet import Parakeet

        if device != "gpu":
            raise ValueError(f"{Path(directory).name}: Parakeet packages run on the GPU only")
        model = Parakeet(directory)
        model.transcribe(np.zeros(SAMPLE_RATE, np.float32))  # warm-up
        short_windows = False
    else:
        model = Whisper(directory, device, short_windows=short_windows)
        model.decode_window(np.zeros(SAMPLE_RATE, np.float32), "en")  # warm-up
    results = []
    for u in utterances:
        audio = u.samples()
        start = time.perf_counter()
        transcript = model.transcribe(audio, language=language, timestamps=timestamps)
        seconds = time.perf_counter() - start
        tokens = sum(len(s.tokens) for s in transcript.segments)
        result = Result(u.id, u.text, transcript.text, len(audio) / SAMPLE_RATE, seconds, tokens)
        result.segments = [(s.start, s.end) for s in transcript.segments]
        results.append(result)
    _score(results, language or "en")
    name = model.name + (" (short windows)" if short_windows else "")
    return Run(name, device, results, timestamps)


def run_nemo(checkpoint: str, utterances: list[Utterance], timestamps: bool = False, language: str = "en") -> Run:
    """Transcribes every utterance with NVIDIA NeMo (float32, CPU, its default greedy
    decoding, whole utterances); segments from its sentence timestamps."""
    from transcribe_model_mlx.export import parakeet

    name = checkpoint.removeprefix("parakeet-")
    nemo = parakeet.load_reference(name)
    results = []
    for u in utterances:
        audio = u.samples()
        start = time.perf_counter()
        hyp = nemo.transcribe([audio], batch_size=1, return_hypotheses=True, timestamps=timestamps, verbose=False)[0]
        seconds = time.perf_counter() - start
        result = Result(u.id, u.text, hyp.text, len(audio) / SAMPLE_RATE, seconds, len(hyp.y_sequence))
        if timestamps:
            result.segments = [(s["start"], s["end"]) for s in hyp.timestamp["segment"]]
        results.append(result)
    _score(results, language)
    return Run(f"nemo/{checkpoint}", "cpu", results, timestamps)


def run_reference(
    checkpoint: str, utterances: list[Utterance], device: str = "cpu", language: str = "en", timestamps: bool = False
) -> Run:
    """The reference implementation for a package's checkpoint: NeMo for Parakeet,
    openai-whisper for Whisper (below)."""
    if checkpoint.startswith("parakeet-"):
        return run_nemo(checkpoint, utterances, timestamps, language)
    return run_whisper(checkpoint, utterances, device, language, timestamps)


def run_whisper(
    checkpoint: str, utterances: list[Utterance], device: str = "cpu", language: str = "en", timestamps: bool = False
) -> Run:
    """Transcribes every utterance with openai-whisper in float32 and greedy: in the same
    fixed 30 s windows as the package decoder without timestamps (`whisper.decode`), or with
    `whisper.transcribe` (temperature 0, no conditioning on previous text, default
    no-speech skip) with `timestamps`."""
    import torch
    import whisper

    model = whisper.load_model(checkpoint, device=device).float().eval()
    options = whisper.DecodingOptions(language=language, without_timestamps=True, fp16=False)
    results = []
    for u in utterances:
        audio = u.samples()
        start = time.perf_counter()
        if timestamps:
            with torch.inference_mode():
                out = whisper.transcribe(
                    model, audio, language=language, temperature=0.0, condition_on_previous_text=False, fp16=False
                )
            seconds = time.perf_counter() - start
            kept = [s for s in out["segments"] if s["text"].strip() and s["start"] != s["end"]]
            tokens = sum(len(s["tokens"]) for s in kept)
            result = Result(u.id, u.text, out["text"].strip(), len(audio) / SAMPLE_RATE, seconds, tokens)
            result.segments = [(s["start"], s["end"]) for s in kept]
            results.append(result)
            continue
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
    return Run(f"openai/{checkpoint}", device, results, timestamps)


def boundary_delta(run: Run, baseline: Run) -> float | None:
    """Median distance (s) from each segment boundary (start and end) of `run` to the nearest
    boundary of `baseline` on the same utterance; None without segments."""
    distances = []
    for a, b in zip(run.results, baseline.results, strict=True):
        theirs = sorted({t for segment in b.segments for t in segment})
        if not theirs:
            continue
        for t in (t for segment in a.segments for t in segment):
            distances.append(min(abs(t - other) for other in theirs))
    if not distances:
        return None
    distances.sort()
    return distances[len(distances) // 2]
