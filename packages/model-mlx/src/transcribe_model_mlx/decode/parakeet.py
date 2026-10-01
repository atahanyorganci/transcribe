"""Parakeet TDT decoding over an exported package, mirroring
`transcribe_model_darwin::Parakeet` (`packages/model-darwin/src/parakeet`) step for step
(`packages/model-darwin/docs/spec/parakeet-decoding.md`).

The Rust tests reproduce the transcripts this module produces (`reference.json`), so any
change to the decoding rules must be made in both places.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import mlx.core as mx
import numpy as np

from transcribe_model_mlx import package
from transcribe_model_mlx.decode.whisper import Segment, Transcript

UNK = "<unk>"
UNK_TEXT = " \u2047 "  # SentencePiece's surface for unknown pieces
SPACE = "\u2581"
SENTENCE_END = ".!?"


class Vocab:
    """SentencePiece pieces in id order (`vocab.sentencepiece`), decode side only. Decodes
    as `SentencePieceProcessor.decode_ids`: pieces joined with `▁` as spaces, the leading
    space of a first normal piece dropped, `<unk>` as ` ⁇ `."""

    def __init__(self, path: Path):
        self.pieces = path.read_text(encoding="utf-8").split("\n")[:-1]

    def decode(self, ids: list[int]) -> str:
        out = []
        for k, i in enumerate(ids):
            piece = self.pieces[i]
            if piece == UNK:
                out.append(UNK_TEXT)
                continue
            text = piece.replace(SPACE, " ")
            if k == 0 and text.startswith(" "):
                text = text[1:]
            out.append(text)
        return "".join(out)

    def starts_word(self, token: int) -> bool:
        return self.pieces[token].startswith(SPACE)


# Window (samples) of the energy that picks chunk starts, and the step between windows.
QUIET_WINDOW = 400
QUIET_HOP = 160


def quietest(audio: np.ndarray, lo: int, hi: int) -> int:
    """Center of the `QUIET_WINDOW`-sample window with the least energy among those starting
    at `lo`, `lo + QUIET_HOP`, … below `hi` (the first on ties). Energies are differences of
    float64 prefix sums, so the Rust decoder picks the same window."""
    lo = max(lo, 0)
    hi = min(hi, len(audio) - QUIET_WINDOW + 1)
    if hi <= lo:
        return lo
    prefix = np.concatenate([[0.0], np.cumsum(audio[lo : hi - 1 + QUIET_WINDOW].astype(np.float64) ** 2)])
    starts = np.arange(0, hi - lo, QUIET_HOP)
    energy = prefix[starts + QUIET_WINDOW] - prefix[starts]
    return lo + int(starts[int(np.argmin(energy))]) + QUIET_WINDOW // 2


def chunks(audio: np.ndarray, size: int, overlap: int) -> list[tuple[int, int, int, int]]:
    """`(start, end, keep_from, keep_to)` samples of each chunk of `audio`: windows of at
    most `size` samples; audio of at most `size` samples is one chunk. Cuts fall at quiet
    points (`quietest`), because Parakeet transcribes a window that starts or ends inside a
    word badly: a chunk starting mid-word can decode to nothing, and one ending mid-word can
    switch language (NeMo does both). A chunk that doesn't reach the end of the audio ends at
    the quietest point of its last `overlap / 2` samples; the next one is planned to start
    `size - overlap` after it (`overlap` at most a quarter of `size`) and starts at the
    quietest point of the half-overlap before that. Each chunk keeps the tokens that start
    in `[keep_from, keep_to)`, cut in the middle of the overlaps."""
    n = len(audio)
    if n <= size:
        return [(0, n, 0, n)]
    overlap = min(overlap, size // 4)
    half = QUIET_WINDOW // 2
    bounds = []
    start = 0
    while start + size < n:
        # Window centers in [start + size - overlap / 2, start + size].
        end = quietest(audio, start + size - overlap // 2 - half, start + size - half + 1)
        planned = start + size - overlap
        following = min(quietest(audio, planned - overlap // 2, planned), end - 1)
        bounds.append((start, end))
        start = following
    bounds.append((start, n))
    out = []
    for k, (start, end) in enumerate(bounds):
        keep_from = 0 if k == 0 else out[-1][3]
        keep_to = n if k + 1 == len(bounds) else (bounds[k + 1][0] + end) // 2
        out.append((start, end, keep_from, keep_to))
    return out


@dataclass
class Token:
    """A decoded token: id, encoder frame and duration in frames, and the chunk it came
    from (index and start sample)."""

    id: int
    frame: int
    duration: int
    offset: int = 0
    chunk: int = 0


@dataclass
class Chunk:
    """Encoder output of one chunk of audio, still on the device."""

    enc: mx.array
    enc_length: mx.array
    frames: int


@dataclass
class Stats:
    chunks: int = 0
    decoder_calls: int = 0
    tokens: list[Token] = field(default_factory=list)


class Parakeet:
    """A Parakeet TDT package loaded on the GPU (graphs compiled, as the Rust runtime does)."""

    def __init__(self, directory: Path, compile: bool = True):
        self.directory = Path(directory)
        manifest = json.loads((self.directory / "manifest.json").read_text())
        self.name = manifest["name"]
        self.config = json.loads((self.directory / manifest["config"]["path"]).read_text())
        self.vocab = Vocab(self.directory / manifest["vocabulary"]["path"])
        graphs = package.load_graphs(self.directory, "gpu", compile)
        self.encoder, self.decoder = graphs["encoder"], graphs["decoder"]
        c = self.config
        self.rate = c["sample_rate"]
        self.frame_samples = c["hop_length"] * c["subsampling"]
        self.buckets = c["audio_buckets"]
        self.blank = c["blank"]
        self.punctuation = set(c["punctuation"])
        self.dtype = getattr(mx, c.get("dtype", "float32"))
        self.stats = Stats()

    # Graph calls -----------------------------------------------------------------------

    def encode(self, samples: np.ndarray) -> Chunk:
        """Encodes at most the largest bucket of audio, zero-padded to the shortest bucket
        that holds it."""
        n = next(b for b in self.buckets if b >= len(samples))
        padded = np.zeros(n, np.float32)
        padded[: len(samples)] = samples
        enc, enc_length = self.encoder(mx.array(padded), mx.array([len(samples)], dtype=mx.int32))
        mx.eval(enc, enc_length)
        return Chunk(enc, enc_length, int(enc_length.item()))

    def initial_state(self) -> list[mx.array]:
        d = self.config["dims"]
        shape = (d["pred_layers"], 1, d["pred_hidden"])
        i32 = lambda v: mx.array([v], dtype=mx.int32)  # noqa: E731
        return [i32(0), i32(self.blank), mx.zeros(shape, self.dtype), mx.zeros(shape, self.dtype), i32(0), i32(-1)]

    def decode(self, chunk: Chunk) -> list[Token]:
        """Greedy TDT decoding of one chunk: calls of `decode_steps` steps until the frame
        reaches the chunk's end."""
        state = self.initial_state()
        tokens = []
        while True:
            labels, frames, durations, *state = self.decoder(chunk.enc, chunk.enc_length, *state)
            self.stats.decoder_calls += 1
            for label, frame, duration in zip(
                np.array(labels).tolist(), np.array(frames).tolist(), np.array(durations).tolist(), strict=True
            ):
                if label >= 0:
                    tokens.append(Token(label, frame, duration))
            if int(state[0].item()) >= chunk.frames:
                return tokens

    # Transcription ---------------------------------------------------------------------

    def chunks(self, audio: np.ndarray, chunk_samples: int | None = None) -> list[tuple[int, int, int, int]]:
        """`(start, end, keep_from, keep_to)` samples of each chunk of `audio`: chunks of
        `chunk_samples` (default and maximum: the largest bucket) overlapping by at least
        `chunk_overlap` (at most a quarter of a chunk), see `chunks`."""
        size = min(chunk_samples or self.buckets[-1], self.buckets[-1])
        return chunks(audio, size, self.config["chunk_overlap"])

    def words(self, tokens: list[Token]) -> list[list[Token]]:
        """Tokens grouped into words: a word starts at a piece beginning with `▁` (or at the
        first token) and takes the pieces that follow, punctuation included."""
        words: list[list[Token]] = []
        for token in tokens:
            if not words or self.vocab.starts_word(token.id):
                words.append([])
            words[-1].append(token)
        return words

    def tokens(self, audio: np.ndarray, chunk_samples: int | None = None) -> list[Token]:
        """Every token of `audio`, chunk by chunk. Overlapping chunks are merged by whole
        words: each chunk keeps the words whose first token starts in its keep range."""
        self.stats = Stats()
        if len(audio) // self.config["hop_length"] < 2:  # NeMo needs two feature frames
            return []
        merged = []
        for index, (start, end, keep_from, keep_to) in enumerate(self.chunks(audio, chunk_samples)):
            chunk = self.encode(audio[start:end])
            self.stats.chunks += 1
            for word in self.words(self.decode(chunk)):
                if keep_from <= start + word[0].frame * self.frame_samples < keep_to:
                    for token in word:
                        token.offset, token.chunk = start, index
                    merged += word
        self.stats.tokens = merged
        return merged

    def token_times(self, tokens: list[Token]) -> list[tuple[float, float]]:
        """Start and end (s) of each token: frame and frame + duration; a punctuation token
        starts and ends where the previous token ends (NeMo `_refine_timestamps_tdt`)."""
        times = []
        for k, token in enumerate(tokens):
            start = token.offset / self.rate + token.frame * self.frame_samples / self.rate
            end = start + token.duration * self.frame_samples / self.rate
            if k > 0 and self.vocab.decode([token.id]) in self.punctuation:
                start = end = times[-1][1]
            times.append((start, end))
        return times

    def transcribe(
        self,
        audio: np.ndarray,
        language: str | None = None,
        timestamps: bool = False,
        chunk_samples: int | None = None,
    ) -> Transcript:
        """Transcribes `audio` (16 kHz). With `timestamps`, one segment per sentence
        (ending at a word that ends with `.`, `!` or `?`), timed by its tokens; without, one
        segment per chunk. `language` is not used by the model; v2 is English-only."""
        tokens = self.tokens(audio, chunk_samples)
        languages = self.config["languages"]
        language = language or (languages[0] if len(languages) == 1 else None)
        segments = []
        if timestamps:
            times = self.token_times(tokens)
            first = 0
            for k, token in enumerate(tokens):
                text = self.vocab.decode([token.id])
                ends_word = k + 1 == len(tokens) or self.vocab.starts_word(tokens[k + 1].id)
                if (text and text[-1] in SENTENCE_END and ends_word) or k + 1 == len(tokens):
                    ids = [t.id for t in tokens[first : k + 1]]
                    text = self.vocab.decode(ids).strip()
                    if text:
                        segments.append(Segment(times[first][0], times[k][1], text, ids))
                    first = k + 1
        else:
            for index, (_start, _end, keep_from, keep_to) in enumerate(self.chunks(audio, chunk_samples)):
                ids = [t.id for t in tokens if t.chunk == index]
                text = self.vocab.decode(ids).strip()
                if text:
                    segments.append(Segment(keep_from / self.rate, min(keep_to, len(audio)) / self.rate, text, ids))
        text = " ".join(s.text for s in segments)
        return Transcript(text=text, language=language, segments=segments)
