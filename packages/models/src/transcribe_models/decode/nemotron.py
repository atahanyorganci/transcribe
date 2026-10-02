"""Nemotron 3.5 ASR decoding on the host, independent of how the models run: the window plan
of the cache-aware encoder, NeMo's greedy RNN-T loop (label looping, batch 1), language
prompts and tags, words, token times and segments. `Nemotron` leaves encoding a window and
one decoder step to a subclass (`transcribe_models.nemotron.Nemotron`, on Core ML); it
mirrors `transcribe_model_darwin::Nemotron` step for step
(`packages/model-darwin/docs/spec/nemotron-decoding.md`).

The Rust tests reproduce the transcripts this module produces (`reference.json`), so any
change to the decoding rules must be made in both places.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from transcribe_models import manifest as manifests
from transcribe_models.decode.parakeet import SENTENCE_END, Token, Vocab
from transcribe_models.decode.whisper import Segment, Transcript

AUTO = "auto"


def subsampled(frames: int) -> int:
    """Encoder frames of `frames` mel frames: three causal stride-2 stages (NeMo's
    `calc_length` with padding 3, kernel 3), each `floor(n / 2) + 1`."""
    for _ in range(3):
        frames = frames // 2 + 1
    return frames


@dataclass(frozen=True)
class Window:
    """One encoder window: `size` encoder frames (the function `window_<size>`), the mel
    frames of its slice from `start` (global index, negative before the audio), `lead`
    virtual frames (16 in the first window, else 0), `mel_valid` valid mel frames from the
    slice start, and `valid` encoder frames kept."""

    size: int
    start: int
    lead: int
    mel_valid: int
    valid: int
    hop: int
    n_fft: int
    mel_frames: int

    def sample_start(self) -> int:
        """Global index of the slice's first sample: one sample of pre-emphasis context
        before the first frame's (centered) STFT window."""
        return self.hop * self.start - self.n_fft // 2 - 1

    def audio(self, audio: np.ndarray) -> np.ndarray:
        """The frontend input: the slice of `audio`, zero outside the audio."""
        n = self.hop * (self.mel_frames - 1) + self.n_fft + 1
        out = np.zeros(n, np.float32)
        lo = self.sample_start()
        a, b = max(lo, 0), min(lo + n, len(audio))
        if b > a:
            out[a - lo : b - lo] = audio[a:b]
        return out

    def end(self, samples: int) -> int:
        """Slice index where the audio ends."""
        return samples - self.sample_start()


def windows(samples: int, sizes: list[int], config: dict) -> list[Window]:
    """The windows that encode `samples` audio: the smallest size that holds the remaining
    frames, else the largest. The first window's slice has `lead` virtual frames and its
    first 8 N - 7 mel frames; every later one has the `mel_cache` frames before its 8 N new
    ones. Their kept frames add up to NeMo's encoded length."""
    hop, sub, cache, lead = config["hop_length"], config["subsampling"], config["mel_cache"], config["lead"]
    n_fft = config["n_fft"]
    drop = config["drop"]
    mel = samples // hop  # NeMo's valid feature frames
    if mel == 0:
        return []
    total = subsampled(mel)
    out: list[Window] = []
    produced, position = 0, 0  # encoder frames kept, next new mel frame
    while produced < total:
        size = next((s for s in sizes if s >= total - produced), sizes[-1])
        frames = sub * size + cache
        start = -lead if not out else position - cache
        new = frames - lead if not out else sub * size
        mel_valid = min(start + frames, mel) - start
        valid = min(size, subsampled(mel_valid) - drop)
        out.append(Window(size, start, lead if not out else 0, mel_valid, valid, hop, n_fft, frames))
        produced += valid
        position += new
    return out


@dataclass
class Stats:
    windows: int = 0
    decoder_calls: int = 0
    tokens: list[Token] = field(default_factory=list)


class Nemotron:
    """A Nemotron package's decoding. Subclasses load the models and implement
    `encode_window`, `initial_state` and `step` (one greedy step)."""

    def __init__(self, directory: Path):
        self.directory = Path(directory)
        manifest = manifests.read(self.directory)
        self.name = manifest["name"]
        self.config = json.loads((self.directory / manifest["config"]["path"]).read_text())
        self._setup(Vocab(self.directory / manifest["vocabulary"]["path"]).pieces)

    def _setup(self, pieces: list[str]) -> None:
        c = self.config
        self.vocab = Vocab.__new__(Vocab)
        self.vocab.pieces = pieces
        self.rate = c["sample_rate"]
        self.frame_samples = c["hop_length"] * c["subsampling"]
        self.windows_sizes = c["windows"]
        self.blank = c["blank"]
        self.max_symbols = c["max_symbols"]
        self.decoder_frames = c["decoder_frames"]
        self.tags = {int(k): v for k, v in c["language_tags"].items()}
        self.stats = Stats()

    # Models ----------------------------------------------------------------------------

    def encode_window(self, window: Window, audio: np.ndarray, prompt: np.ndarray) -> np.ndarray:
        """The window's kept encoder frames, `[valid, joint_hidden]`; windows are encoded in
        order (the encoder carries its caches from one to the next)."""
        raise NotImplementedError

    def initial_state(self):
        raise NotImplementedError

    def block(self, frames: np.ndarray, label: int, state) -> tuple[list[int], object]:
        """The prediction network on `label` with `state`, then the joint on each of the
        `decoder_frames` encoder rows `frames` (zero rows past the encoded frames). Returns
        the best token of each row (blank included) and the prediction network's state
        after `label`."""
        raise NotImplementedError

    # Decoding --------------------------------------------------------------------------

    def windows(self, samples: int) -> list[Window]:
        return windows(samples, self.windows_sizes, self.config)

    def prompt(self, language: str | None) -> np.ndarray:
        """The one-hot language prompt: `language` (a code or locale of the prompt
        dictionary) or `auto` (detect)."""
        prompts = self.config["prompts"]
        key = language or AUTO
        if key not in prompts:
            raise ValueError(f"unsupported language {language!r}")
        out = np.zeros(self.config["dims"]["num_prompts"], np.float32)
        out[prompts[key]] = 1.0
        return out

    def decode(self, enc: np.ndarray) -> list[Token]:
        """Greedy RNN-T decoding of every encoder frame (NeMo's label looping, batch 1): a
        blank advances one frame; a non-blank token is emitted at the current frame and its
        state is kept; after `max_symbols` emissions at one frame, the frame advances by
        one. The prediction network's output only changes at an emission, so one `block`
        call scans up to `decoder_frames` frames to the next emission."""
        label, state = self.blank, self.initial_state()
        frames, k = enc.shape[0], self.decoder_frames
        t, count, last_t = 0, 0, -1
        tokens = []
        while t < frames:
            rows = np.zeros((k, enc.shape[1]), np.float32)
            n = min(k, frames - t)
            rows[:n] = enc[t : t + n]
            best, after = self.block(rows, label, state)
            self.stats.decoder_calls += 1
            emitted = next((i for i in range(n) if best[i] != self.blank), None)
            if emitted is None:
                t += n
                continue
            t += emitted
            count = count + 1 if last_t == t else 1
            last_t = t
            label, state = best[emitted], after
            tokens.append(Token(label, t, 1))
            if count >= self.max_symbols:
                t += 1
        return tokens

    def tokens(self, audio: np.ndarray, language: str | None = None) -> list[Token]:
        """Every token of `audio` (language tags included): window by window, then the
        greedy loop over all frames (the same tokens as decoding each window as it comes,
        which the Rust decoder does)."""
        self.stats = Stats()
        prompt = self.prompt(language)
        plan = self.windows(len(audio))
        if not plan:
            return []
        enc = np.concatenate([self.encode_window(w, audio, prompt) for w in plan])
        self.stats.windows = len(plan)
        self.stats.tokens = self.decode(enc)
        return self.stats.tokens

    def token_times(self, tokens: list[Token]) -> list[tuple[float, float]]:
        """Start and end (s) of each token: its frame, one frame long (NeMo's RNN-T
        timestamps)."""
        frame = self.frame_samples / self.rate
        return [(t.frame * frame, (t.frame + 1) * frame) for t in tokens]

    def detected(self, tokens: list[Token]) -> str | None:
        """The language of the most frequent tag (the first on ties), if any."""
        tags = [self.tags[t.id] for t in tokens if t.id in self.tags]
        if not tags:
            return None
        counts = Counter(tags)
        return max(counts, key=lambda code: (counts[code], -tags.index(code)))

    def transcribe(self, audio: np.ndarray, language: str | None = None, timestamps: bool = False) -> Transcript:
        """Transcribes `audio` (16 kHz) in `language` (or detected). Language tags are
        dropped from the text. With `timestamps`, one segment per sentence (ending at a
        word that ends with `.`, `!` or `?`), timed by its tokens; without, one segment for
        the whole audio."""
        all_tokens = self.tokens(audio, language)
        detected = self.detected(all_tokens)
        if language is not None:
            language = language.split("-")[0]
        tokens = [t for t in all_tokens if t.id not in self.tags]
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
            ids = [t.id for t in tokens]
            text = self.vocab.decode(ids).strip()
            if text:
                segments.append(Segment(0.0, len(audio) / self.rate, text, ids))
        text = " ".join(s.text for s in segments)
        return Transcript(text=text, language=language or detected, segments=segments)
