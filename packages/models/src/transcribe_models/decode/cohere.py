"""Cohere Transcribe decoding on the host, independent of how the models run: the reference's
chunks of long audio (`CohereAsrFeatureExtractor`), the prompt, greedy decoding to
end-of-text, the vocabulary (SentencePiece with byte fallback, special tokens skipped) and
the transcript. `Cohere` leaves encoding a chunk and one decoder step to a subclass
(`transcribe_models.cohere.Cohere`, on Core ML); it mirrors `transcribe_model_darwin::Cohere`
step for step (`packages/model-darwin/docs/spec/cohere-decoding.md`).

The Rust tests reproduce the transcripts this module produces (`reference.json`), so any
change to the decoding rules must be made in both places.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from transcribe_models import manifest as manifests
from transcribe_models.decode.whisper import Segment, Transcript

SPACE = "\u2581"
BYTE = re.compile(r"<0x([0-9A-F]{2})>")


class Vocab:
    """Pieces in id order (`vocab.sentencepiece`), decode side only: special tokens skipped,
    runs of byte pieces (`<0xE3>`) decoded as UTF-8 (invalid bytes replaced), `▁` as a
    space."""

    def __init__(self, pieces: list[str], special: set[int]):
        self.pieces = pieces
        self.special = special

    def decode(self, ids: list[int]) -> str:
        out, pending = [], bytearray()
        for i in ids:
            if i in self.special or i >= len(self.pieces):
                continue
            piece = self.pieces[i]
            if m := BYTE.fullmatch(piece):
                pending.append(int(m.group(1), 16))
                continue
            if pending:
                out.append(pending.decode("utf-8", errors="replace"))
                pending.clear()
            out.append(piece.replace(SPACE, " "))
        if pending:
            out.append(pending.decode("utf-8", errors="replace"))
        return "".join(out)


def chunks(audio: np.ndarray, config: dict) -> list[tuple[int, int]]:
    """`(start, end)` samples of each chunk, as the reference's feature extractor cuts them:
    audio of at most `max_clip - search` samples (30 s) is one chunk; longer audio is cut
    into chunks of at most `max_clip` (35 s), each ending at the start of the quietest
    `energy_window`-sample window (1,600, non-overlapping, the first on ties) of its last
    `search` samples (5 s), unless the rest of the audio fits. Energies are float64 sums of
    squares (differences of sequential prefix sums), so the Rust decoder picks the same
    window."""
    n = len(audio)
    size, search, window = config["max_clip"], config["search"], config["energy_window"]
    if n <= size - search:
        return [(0, n)]
    out = []
    start = 0
    while start < n:
        if start + size >= n:
            out.append((start, n))
            break
        lo, hi = max(start, start + size - search), min(start + size, n)
        if hi - lo <= window:
            split = (lo + hi) // 2
        else:
            prefix = np.concatenate([[0.0], np.cumsum(audio[lo:hi].astype(np.float64) ** 2)])
            starts = np.arange(0, hi - lo - window, window)
            energies = prefix[starts + window] - prefix[starts]
            split = lo + int(starts[int(np.argmin(energies))])
        split = max(start + 1, min(split, n))
        out.append((start, split))
        start = split
    return [(a, b) for a, b in out if b > a]


@dataclass
class Stats:
    chunks: int = 0
    decoder_calls: int = 0
    tokens: list[list[int]] = field(default_factory=list)


class Cohere:
    """A Cohere package's decoding. Subclasses load the models and implement `encode` (one
    chunk: fills the decoder's cross-attention) and `step` (one token at an offset)."""

    def __init__(self, directory: Path):
        self.directory = Path(directory)
        manifest = manifests.read(self.directory)
        self.name = manifest["name"]
        self.config = json.loads((self.directory / manifest["config"]["path"]).read_text())
        pieces = (self.directory / manifest["vocabulary"]["path"]).read_text(encoding="utf-8").split("\n")[:-1]
        self._setup(pieces)

    def _setup(self, pieces: list[str]) -> None:
        c = self.config
        self.vocab = Vocab(pieces, set(c["special_tokens"]))
        self.rate = c["sample_rate"]
        self.eos = c["eos"]
        self.positions = c["dims"]["dec_positions"]
        self.buckets = c["audio_buckets"]
        self.stats = Stats()

    # Models ----------------------------------------------------------------------------

    def encode(self, samples: np.ndarray) -> None:
        """Encodes one chunk (at most the largest bucket, zero-padded to the shortest that
        holds it) into the decoder's cross-attention."""
        raise NotImplementedError

    def step(self, token: int, offset: int) -> np.ndarray:
        """The decoder on `token` at position `offset` (its self-attention caches written
        there): the next token's logits `[vocab]`."""
        raise NotImplementedError

    def prompt_logits(self, prompt: list[int]) -> np.ndarray | None:
        """The whole prompt at offsets 0 to `len(prompt) - 1` in one call, if the package can
        (version 2): its self-attention keys and values written into the decoder's caches,
        and the logits after its last token; `None` to step through it."""
        return None

    # Decoding --------------------------------------------------------------------------

    def chunks(self, audio: np.ndarray) -> list[tuple[int, int]]:
        return chunks(audio, self.config)

    def prompt(self, language: str | None) -> list[int]:
        """The decoder prompt for `language` (default `default_language`, English)."""
        prompts = self.config["prompts"]
        code = language or self.config["default_language"]
        if code not in prompts:
            raise ValueError(f"unsupported language {language!r}")
        return prompts[code]

    def decode_chunk(self, samples: np.ndarray, prompt: list[int]) -> list[int]:
        """Greedy decoding of one chunk: the prompt from offset 0 (at once, or token by
        token), then the best token (the first on ties) until end-of-text or the last decoder
        position.
        Returns the generated tokens without end-of-text."""
        self.encode(samples)
        logits = self.prompt_logits(prompt)
        if logits is not None:
            self.stats.decoder_calls += 1
        else:
            for offset, token in enumerate(prompt):
                logits = self.step(token, offset)
                self.stats.decoder_calls += 1
        tokens = []
        offset = len(prompt)
        while True:
            token = int(np.argmax(logits))
            if token == self.eos:
                break
            tokens.append(token)
            if offset >= self.positions:
                break
            logits = self.step(token, offset)
            self.stats.decoder_calls += 1
            offset += 1
        return tokens

    def transcribe(self, audio: np.ndarray, language: str | None = None, timestamps: bool = False) -> Transcript:
        """Transcribes `audio` (16 kHz) in `language` (default English): one segment per
        chunk (the model has no timestamps; `timestamps` changes nothing), chunk texts
        joined with a space, or without one for Japanese and Chinese."""
        self.stats = Stats()
        code = language or self.config["default_language"]
        prompt = self.prompt(code)
        segments = []
        for start, end in self.chunks(audio):
            ids = self.decode_chunk(audio[start:end], prompt)
            self.stats.chunks += 1
            self.stats.tokens.append(ids)
            text = self.vocab.decode(ids).strip()
            if text:
                segments.append(Segment(start / self.rate, end / self.rate, text, ids))
        separator = "" if code in self.config["no_space_languages"] else " "
        return Transcript(text=separator.join(s.text for s in segments), language=code, segments=segments)
