"""Whisper decoding over an exported package, mirroring `transcribe_model_darwin::Whisper`
(`packages/model-darwin/src/whisper`) step for step.

The Rust tests reproduce the transcripts this module produces (`reference.json`), so any
change to the decoding rules must be made in both places.
"""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass, field
from pathlib import Path

import mlx.core as mx
import numpy as np

from transcribe_model_mlx import package


@dataclass
class Segment:
    start: float
    end: float
    text: str
    tokens: list[int]


@dataclass
class Transcript:
    text: str
    language: str | None
    segments: list[Segment]


@dataclass
class Window:
    """One decoded window."""

    language: str
    # Sampled tokens, without the prompt and end-of-text.
    tokens: list[int]
    # Sum of the sampled tokens' log-probabilities, end-of-text included (`GreedyDecoder`).
    sum_logprob: float = 0.0
    # Probability of `<|nospeech|>` after `<|startoftranscript|>`.
    no_speech_prob: float = 0.0
    # Per sampled token: top-1 minus top-2 logit after suppression (filled on request).
    margins: list[float] = field(default_factory=list)

    @property
    def avg_logprob(self) -> float:
        return self.sum_logprob / (len(self.tokens) + 1)


# Long-form decoding (`whisper.transcribe`): mel frames per second, encoder frames per
# timestamp step, seconds per timestamp step, and the no-speech skip thresholds.
FRAMES_PER_SECOND = 100
INPUT_STRIDE = 2
TIME_PRECISION = 0.02
NO_SPEECH_THRESHOLD = 0.6
LOGPROB_THRESHOLD = -1.0


def split_window(
    tokens: list[int], timestamp_begin: int, time_offset: float, segment_frames: int
) -> tuple[list[tuple[float, float, list[int]]], int]:
    """Splits a timestamped window into `(start, end, tokens)` segments and returns how many
    mel frames to advance, as `whisper.transcribe` does.

    Segments end where two timestamps follow each other. If the window ends with a single
    timestamp, every segment is complete and the whole window is consumed; otherwise the next
    window starts at the last complete segment's end, so cut-off speech is decoded again."""
    is_timestamp = [t >= timestamp_begin for t in tokens]
    single_ending = is_timestamp[-2:] == [False, True]
    consecutive = [i + 1 for i in range(len(tokens) - 1) if is_timestamp[i] and is_timestamp[i + 1]]
    segments = []
    if consecutive:
        slices = consecutive + ([len(tokens)] if single_ending else [])
        last = 0
        for current in slices:
            sliced = tokens[last:current]
            start = time_offset + (sliced[0] - timestamp_begin) * TIME_PRECISION
            end = time_offset + (sliced[-1] - timestamp_begin) * TIME_PRECISION
            segments.append((start, end, sliced))
            last = current
        advance = segment_frames if single_ending else (tokens[last - 1] - timestamp_begin) * INPUT_STRIDE
    else:
        duration = segment_frames / FRAMES_PER_SECOND
        timestamps = [t for t in tokens if t >= timestamp_begin]
        if timestamps and timestamps[-1] != timestamp_begin:
            duration = (timestamps[-1] - timestamp_begin) * TIME_PRECISION
        segments.append((time_offset, time_offset + duration, tokens))
        advance = segment_frames
    # Never stall (not reachable under the timestamp rules, but cheap to rule out).
    return segments, advance if advance > 0 else segment_frames


class Vocab:
    """tiktoken vocabulary (`<base64 token bytes> <rank>` per line), decode side only."""

    def __init__(self, path: Path):
        tokens: dict[int, bytes] = {}
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            encoded, rank = line.split(" ")
            tokens[int(rank)] = base64.b64decode(encoded) if encoded.rstrip("=") else b""
        self.tokens = [tokens.get(i, b"") for i in range(max(tokens) + 1)]

    def decode(self, ids: list[int]) -> str:
        """Text of `ids`; special tokens (ids past the vocabulary) are skipped."""
        data = b"".join(self.tokens[i] for i in ids if i < len(self.tokens))
        return data.decode("utf-8", errors="replace")


class Whisper:
    """A Whisper package loaded for one device. Graphs are compiled on the GPU, as
    `transcribe_model_darwin::Whisper` does by default, so both decode identically."""

    def __init__(self, directory: Path, device: str = "gpu", compile: bool | None = None):
        self.directory = Path(directory)
        manifest = json.loads((self.directory / "manifest.json").read_text())
        self.name = manifest["name"]
        self.config = json.loads((self.directory / manifest["config"]["path"]).read_text())
        self.vocab = Vocab(self.directory / manifest["vocabulary"]["path"])
        self.device = device
        graphs = package.load_graphs(self.directory, device, device == "gpu" if compile is None else compile)
        self.encoder, self.decoder, self.sampler = graphs["encoder"], graphs["decoder"], graphs["sampler"]
        self.dims = self.config["dims"]
        self.tokens = self.config["tokens"]
        vocab = self.dims["n_vocab"]
        suppress = np.zeros(vocab, np.float32)
        suppress[self.config["suppress_tokens"]] = -np.inf
        first = suppress.copy()
        first[self.config["suppress_blank"]] = -np.inf
        self.suppress, self.suppress_first = mx.array(suppress), mx.array(first)

    @property
    def multilingual(self) -> bool:
        return self.config["multilingual"]

    def languages(self) -> list[str]:
        return sorted(self.config["languages"]) if self.multilingual else ["en"]

    # Graph calls -----------------------------------------------------------------------

    def encode(self, window: np.ndarray) -> tuple[mx.array, mx.array]:
        """Encodes one window, zero-padded to `chunk_samples`."""
        n = self.config["chunk_samples"]
        padded = np.zeros(n, np.float32)
        padded[: len(window)] = window[:n]
        return tuple(self.encoder(mx.array(padded)))

    def empty_cache(self) -> tuple[mx.array, mx.array]:
        d = self.dims
        shape = (d["n_text_layer"], 1, d["n_text_ctx"], d["n_text_state"])
        dtype = getattr(mx, self.config.get("dtype", "float32"))
        return mx.zeros(shape, dtype=dtype), mx.zeros(shape, dtype=dtype)

    def step(self, token: int, offset: int, cache, cross):
        """One decoder step; returns `[n_vocab]` logits and the updated cache."""
        logits, *cache = self.decoder(
            mx.array([[token]], dtype=mx.int32), mx.array([offset], dtype=mx.int32), *cache, *cross
        )
        return logits[0, -1], cache

    # Decoding --------------------------------------------------------------------------

    def detect_language(self, cross) -> str:
        """Most likely language token after `<|startoftranscript|>`."""
        logits, _ = self.step(self.tokens["sot"], 0, self.empty_cache(), cross)
        logits = np.array(logits)
        languages = self.config["languages"]
        # Like Rust's `Iterator::max_by` over the sorted codes: the last maximum wins ties.
        best = None
        for code in sorted(languages):
            if best is None or logits[languages[code]] >= logits[languages[best]]:
                best = code
        return best

    def prompt(self, language: str, task: str = "transcribe", timestamps: bool = False) -> list[int]:
        t = self.tokens
        prompt = [t["sot"]]
        if self.multilingual:
            prompt += [self.config["languages"][language], t[task]]
        return prompt if timestamps else prompt + [t["no_timestamps"]]

    def decode(
        self, cross, prompt: list[int], max_tokens: int, timestamps: bool = False, margins: bool = False
    ) -> Window:
        """Greedy decoding with Whisper's rules (`SuppressTokens`, `SuppressBlank`, and
        `ApplyTimestampRules` if `timestamps`), through the `sampler` graph."""
        cache = self.empty_cache()
        window = Window(language="", tokens=[])
        for offset, token in enumerate(prompt):
            logits, cache = self.step(token, offset, cache, cross)
            if token == self.tokens["sot"]:
                window.no_speech_prob = float(mx.softmax(logits)[self.tokens["no_speech"]].item())
        offset = len(prompt)
        max_tokens = min(max_tokens, self.dims["n_text_ctx"] - offset)
        state = [mx.array([v], dtype=mx.int32) for v in (0, -1, -1, -1)]
        flag = mx.array([timestamps])
        while len(window.tokens) < max_tokens:
            bias = self.suppress_first if not window.tokens else self.suppress
            token, logprob, *next_state = self.sampler(logits.reshape(1, 1, -1), bias, flag, *state)
            token = int(token.item())
            window.sum_logprob += float(logprob.item())
            if margins:
                top2 = mx.topk(logits + bias, 2)
                window.margins.append(float(mx.max(top2) - mx.min(top2)))
            if token == self.tokens["eot"]:
                break
            window.tokens.append(token)
            state = next_state
            logits, cache = self.step(token, offset, cache, cross)
            offset += 1
        return window

    def decode_window(
        self,
        samples: np.ndarray,
        language: str | None = None,
        task: str = "transcribe",
        max_tokens: int | None = None,
        timestamps: bool = False,
        margins: bool = False,
    ) -> Window:
        """Encodes and decodes one window; detects the language first if `language` is None."""
        cross = self.encode(samples)
        if language is None:
            language = self.detect_language(cross) if self.multilingual else "en"
        prompt = self.prompt(language, task, timestamps)
        window = self.decode(cross, prompt, max_tokens or self.config["max_tokens"], timestamps, margins)
        window.language = language
        return window

    def transcribe(
        self,
        audio: np.ndarray,
        language: str | None = None,
        task: str = "transcribe",
        max_tokens: int | None = None,
        timestamps: bool = False,
    ) -> Transcript:
        """Transcribes `audio`; the language detected on the first window is kept.

        Without `timestamps`: fixed 30 s windows, each decoded as `whisper.decode` with
        `without_timestamps=True`, one segment per window.

        With `timestamps`: `whisper.transcribe` with greedy decoding (temperature 0, no
        conditioning on previous text): segments come from timestamp tokens, the next window
        starts where the last complete segment ended, and windows that are likely silence
        (no-speech probability > 0.6 and average log-probability < -1) are skipped."""
        if not timestamps:
            return self._fixed_windows(audio, language, task, max_tokens)
        hop = self.config["sample_rate"] // FRAMES_PER_SECOND
        n_frames = self.config["chunk_samples"] // hop
        content_frames = len(audio) // hop
        segments, seek = [], 0
        while seek < content_frames:
            time_offset = seek / FRAMES_PER_SECOND
            segment_frames = min(n_frames, content_frames - seek)
            samples = audio[seek * hop : (seek + segment_frames) * hop]
            window = self.decode_window(samples, language, task, max_tokens, timestamps=True)
            language = window.language
            if window.no_speech_prob > NO_SPEECH_THRESHOLD and window.avg_logprob <= LOGPROB_THRESHOLD:
                seek += segment_frames
                continue
            pieces, advance = split_window(window.tokens, self.tokens["timestamp_begin"], time_offset, segment_frames)
            for start, end, tokens in pieces:
                text = self.vocab.decode([t for t in tokens if t < self.tokens["eot"]]).strip()
                # Like whisper.transcribe, which clears instantaneous and empty segments.
                if start != end and text:
                    segments.append(Segment(start=start, end=end, text=text, tokens=tokens))
            seek += advance
        text = " ".join(s.text for s in segments)
        return Transcript(text=text, language=language, segments=segments)

    def _fixed_windows(self, audio, language, task, max_tokens) -> Transcript:
        rate, chunk = self.config["sample_rate"], self.config["chunk_samples"]
        segments = []
        for start in range(0, len(audio), chunk):
            samples = audio[start : start + chunk]
            window = self.decode_window(samples, language, task, max_tokens)
            language = window.language
            segments.append(
                Segment(
                    start=start / rate,
                    end=(start + len(samples)) / rate,
                    text=self.vocab.decode(window.tokens).strip(),
                    tokens=window.tokens,
                )
            )
        text = " ".join(s.text for s in segments if s.text)
        return Transcript(text=text, language=language, segments=segments)
