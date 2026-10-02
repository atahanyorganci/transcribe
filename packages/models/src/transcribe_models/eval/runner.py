"""Transcribes an evaluation set with an exported package (through the Python twin of the
Rust decoder) or with the reference implementation (openai-whisper, NeMo), and scores the
transcripts."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

from transcribe_models import manifest as manifests
from transcribe_models.eval import wer
from transcribe_models.eval.datasets import SAMPLE_RATE, Utterance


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
        r.errors = wer.errors(normalize(r.reference), normalize(r.hypothesis), language)


def architecture_of(directory: Path) -> str:
    return manifests.read(directory)["architecture"]


def checkpoint_of(directory: Path) -> str:
    """The checkpoint a package was exported from: OpenAI Whisper (`tiny.en`, `large-v3`, …),
    NeMo's file stem (`parakeet-tdt-0.6b-v2`, `parakeet_realtime_eou_120m-v1`, …), …"""
    return Path(urlparse(manifests.read(directory)["source"]).path).stem


def run_package(
    directory: Path,
    utterances: list[Utterance],
    language: str | None = "en",
    timestamps: bool = False,
    short_windows: bool = False,
    scoring: str | None = None,
    latency: float | None = None,
) -> Run:
    """Transcribes every utterance with the package's Core ML models, through the Python
    twin of the Rust decoder (on the package's compute units): Whisper in fixed 30 s windows,
    or by long-form decoding with `timestamps`; Parakeet whole (chunked above 30 s);
    Nemotron in encoder windows, or streamed (`latency`, pushed 100 ms at a time). Scored in
    `scoring` (default: `language`, else English)."""
    architecture = architecture_of(directory)
    if architecture == "parakeet-tdt":
        from transcribe_models.parakeet import Parakeet

        model = Parakeet(directory)
        model.transcribe(np.zeros(SAMPLE_RATE, np.float32))  # warm-up
        short_windows = False
    elif architecture == "nemotron-rnnt":
        from transcribe_models.nemotron import Nemotron

        model = Nemotron(directory)
        model.transcribe(np.zeros(SAMPLE_RATE, np.float32))  # warm-up
        short_windows = False
        if latency is not None:
            _stream(model, np.zeros(SAMPLE_RATE, np.float32), None, latency)  # warm-up
    elif architecture == "cohere-asr":
        from transcribe_models.cohere import Cohere

        model = Cohere(directory)
        model.transcribe(np.zeros(SAMPLE_RATE, np.float32))  # warm-up
        short_windows = False
    else:
        from transcribe_models.whisper import Whisper

        model = Whisper(directory, short_windows=short_windows)
        model.decode_window(np.zeros(SAMPLE_RATE, np.float32), "en")  # warm-up
    streamed = latency is not None and architecture == "nemotron-rnnt"
    results = []
    for u in utterances:
        audio = u.samples()
        start = time.perf_counter()
        if streamed:
            transcript = _stream(model, audio, language, latency)
        else:
            transcript = model.transcribe(audio, language=language, timestamps=timestamps)
        seconds = time.perf_counter() - start
        tokens = sum(len(s.tokens) for s in transcript.segments)
        result = Result(u.id, u.text, transcript.text, len(audio) / SAMPLE_RATE, seconds, tokens)
        result.segments = [(s.start, s.end) for s in transcript.segments]
        results.append(result)
    _score(results, scoring or language or "en")
    name = model.name + (" (short windows)" if short_windows else "")
    if streamed:
        name += f" (stream {stream_seconds(model, latency):.2f} s)"
    return Run(name, "coreml", results, timestamps)


PUSH = SAMPLE_RATE // 10  # stream pushes: 100 ms


def stream_seconds(model, latency: float) -> float:
    """The chunk (s) of a Nemotron stream with `latency`."""
    return (model.stream_context(latency) + 1) * model.frame_samples / model.rate


def _stream(model, audio: np.ndarray, language: str | None, latency: float):
    stream = model.stream(language, latency)
    for start in range(0, len(audio), PUSH):
        stream.push(audio[start : start + PUSH])
    return stream.finish()


def run_nemo(
    checkpoint: str,
    utterances: list[Utterance],
    timestamps: bool = False,
    language: str | None = "en",
    scoring: str | None = None,
    latency: float | None = None,
) -> Run:
    """Transcribes every utterance with NVIDIA NeMo (float32, CPU, its default greedy
    decoding, whole utterances); segments from its sentence timestamps. The cache-aware
    models (`reference.nemotron`) run offline with the attention context of the package's
    offline windows, or of a stream with `latency` (offline with a stream's context is what
    the stream computes), prompted with `language` (`None`: detect); their language tags and
    utterance ends are dropped."""
    from transcribe_models.reference import nemotron

    prompt = {}
    suffix = ""
    if name := nemotron.name_of(checkpoint):
        nemo = nemotron.load(name)
        if latency is not None:
            c = nemotron.CHECKPOINTS[name]
            target = round(latency * SAMPLE_RATE)
            right = min(c.streams, key=lambda r: (abs((r + 1) * 1280 - target), r))
            nemotron.set_context(nemo, right)
            suffix = f" (stream {(right + 1) * 0.08:.2f} s)"
        if nemotron.has_prompt(nemo):
            prompt = {"target_lang": nemotron.nemo_language(nemo, language)}
        clean = nemotron.HIDDEN
    else:
        from transcribe_models.reference import parakeet

        nemo = parakeet.load(checkpoint.removeprefix("parakeet-"))
        clean = None
    results = []
    for u in utterances:
        audio = u.samples()
        start = time.perf_counter()
        hyp = nemo.transcribe(
            [audio], batch_size=1, return_hypotheses=True, timestamps=timestamps, verbose=False, **prompt
        )[0]
        nemo.eval()  # `transcribe` leaves the encoder in training mode (lesson MODELS-L-0005)
        seconds = time.perf_counter() - start
        text = " ".join(clean.sub(" ", hyp.text).split()) if clean else hyp.text
        result = Result(u.id, u.text, text, len(audio) / SAMPLE_RATE, seconds, len(hyp.y_sequence))
        if timestamps:
            segments = hyp.timestamp["segment"]
            result.segments = [
                (s["start"], s["end"]) for s in segments if not (clean and clean.fullmatch(s["segment"]))
            ]
        results.append(result)
    _score(results, scoring or language or "en")
    return Run(f"nemo/{checkpoint}{suffix}", "cpu", results, timestamps)


def is_nemo(checkpoint: str) -> bool:
    from transcribe_models.reference import nemotron

    return checkpoint.startswith("parakeet-") or nemotron.name_of(checkpoint) is not None


def run_reference(
    checkpoint: str,
    utterances: list[Utterance],
    device: str = "cpu",
    language: str | None = "en",
    timestamps: bool = False,
    scoring: str | None = None,
    latency: float | None = None,
) -> Run:
    """The reference implementation for a package's checkpoint: NeMo for Parakeet and the
    cache-aware models (at a stream's `latency`), transformers for Cohere, openai-whisper for
    Whisper (below)."""
    if is_nemo(checkpoint):
        return run_nemo(checkpoint, utterances, timestamps, language, scoring, latency)
    if checkpoint.startswith("cohere-"):
        return run_transformers(checkpoint, utterances, language, scoring)
    run = run_whisper(checkpoint, utterances, device, language or "en", timestamps)
    if scoring and scoring != (language or "en"):
        _score(run.results, scoring)
    return run


def _transformers_child(queue, audio: list[np.ndarray], language: str) -> None:
    from transcribe_models.reference import cohere

    processor, model = cohere.load()
    out = []
    for samples in audio:
        start = time.perf_counter()
        text, tokens = cohere.generate(processor, model, samples, language)
        out.append((text.strip(), time.perf_counter() - start, sum(len(t) for t in tokens)))
    queue.put(out)


def run_transformers(
    checkpoint: str, utterances: list[Utterance], language: str | None = "en", scoring: str | None = None
) -> Run:
    """Transcribes every utterance with transformers' Cohere Transcribe (float32, CPU, greedy,
    its chunking above 30 s), in a child process (it doesn't share one with Core ML well)."""
    import multiprocessing

    from transcribe_models.reference import cohere

    code = language or cohere.DEFAULT_LANGUAGE
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    audio = [u.samples() for u in utterances]
    child = context.Process(target=_transformers_child, args=(queue, audio, code))
    child.start()
    out = queue.get()
    child.join()
    results = [
        Result(u.id, u.text, text, len(samples) / SAMPLE_RATE, seconds, tokens)
        for u, samples, (text, seconds, tokens) in zip(utterances, audio, out, strict=True)
    ]
    _score(results, scoring or code)
    return Run(f"transformers/{checkpoint}", "cpu", results, False)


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
