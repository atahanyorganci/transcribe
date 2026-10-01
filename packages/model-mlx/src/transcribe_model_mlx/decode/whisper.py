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
    tokens: list[int]
    # Per sampled token: top-1 minus top-2 logit after suppression (filled on request).
    margins: list[float] = field(default_factory=list)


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
    """A Whisper package loaded for one device."""

    def __init__(self, directory: Path, device: str = "gpu"):
        self.directory = Path(directory)
        manifest = json.loads((self.directory / "manifest.json").read_text())
        self.name = manifest["name"]
        self.config = json.loads((self.directory / manifest["config"]["path"]).read_text())
        self.vocab = Vocab(self.directory / manifest["vocabulary"]["path"])
        graphs = package.load_graphs(self.directory, device)
        self.encoder, self.decoder = graphs["encoder"], graphs["decoder"]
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

    def prompt(self, language: str, task: str = "transcribe") -> list[int]:
        t = self.tokens
        if not self.multilingual:
            return [t["sot"], t["no_timestamps"]]
        return [t["sot"], self.config["languages"][language], t[task], t["no_timestamps"]]

    def decode(self, cross, prompt: list[int], max_tokens: int, margins: bool = False) -> Window:
        """Greedy decoding with Whisper's token suppression (`SuppressTokens`, `SuppressBlank`)."""
        cache = self.empty_cache()
        for offset, token in enumerate(prompt):
            logits, cache = self.step(token, offset, cache, cross)
        offset = len(prompt)
        max_tokens = min(max_tokens, self.dims["n_text_ctx"] - offset)
        window = Window(language="", tokens=[])
        while len(window.tokens) < max_tokens:
            biased = logits + (self.suppress_first if not window.tokens else self.suppress)
            token = int(mx.argmax(biased).item())
            if margins:
                top2 = mx.topk(biased, 2)
                window.margins.append(float(mx.max(top2) - mx.min(top2)))
            if token == self.tokens["eot"]:
                break
            window.tokens.append(token)
            logits, cache = self.step(token, offset, cache, cross)
            offset += 1
        return window

    def decode_window(
        self,
        samples: np.ndarray,
        language: str | None = None,
        task: str = "transcribe",
        max_tokens: int | None = None,
        margins: bool = False,
    ) -> Window:
        """Encodes and decodes one window; detects the language first if `language` is None."""
        cross = self.encode(samples)
        if language is None:
            language = self.detect_language(cross) if self.multilingual else "en"
        window = self.decode(cross, self.prompt(language, task), max_tokens or self.config["max_tokens"], margins)
        window.language = language
        return window

    def transcribe(
        self,
        audio: np.ndarray,
        language: str | None = None,
        task: str = "transcribe",
        max_tokens: int | None = None,
    ) -> Transcript:
        """Fixed 30 s windows; the language detected on the first window is kept."""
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
