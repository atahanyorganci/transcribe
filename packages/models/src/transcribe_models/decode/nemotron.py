"""Decoding of NVIDIA's cache-aware RNN-T models (Nemotron 3.5 ASR, Parakeet realtime EOU) on
the host, independent of how the models run: the window plans of the cache-aware encoder
(offline, and streaming as audio arrives), NeMo's greedy RNN-T loop (label looping, batch 1),
language prompts and tags, end-of-utterance tokens, token times and segments. `Nemotron` leaves
encoding a window and one decoder call to a subclass (`transcribe_models.nemotron.Nemotron`, on
Core ML); it mirrors `transcribe_model_darwin::Nemotron` step for step
(`packages/model-darwin/docs/spec/nemotron-decoding.md`).

The Rust tests reproduce the transcripts and stream updates this module produces
(`reference.json`), so any change to the decoding rules must be made in both places.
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
    """One encoder window: `size` encoder frames from encoder frame `frame` with attention
    chunks of `chunk` frames (the function `window_<size>_chunk_<chunk>`), `cached` frames of
    attention cache before it (0: the encoder ignores its caches), the mel frames of its
    slice from `start` (global index, negative before the audio), `lead` virtual frames (the
    slice's frames before the audio), `mel_valid` valid mel frames from the slice start, and
    `valid` encoder frames kept."""

    size: int
    chunk: int
    frame: int
    cached: int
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

    def sample_end(self) -> int:
        """Global index after the slice's last sample (the last frame's STFT window)."""
        return self.sample_start() + self.hop * (self.mel_frames - 1) + self.n_fft + 1

    def audio(self, audio: np.ndarray) -> np.ndarray:
        """The frontend input: the slice of `audio`, zero outside the audio."""
        n = self.sample_end() - self.sample_start()
        out = np.zeros(n, np.float32)
        lo = self.sample_start()
        a, b = max(lo, 0), min(lo + n, len(audio))
        if b > a:
            out[a - lo : b - lo] = audio[a:b]
        return out

    def end(self, samples: int) -> int:
        """Slice index where the audio (`samples` long) ends."""
        return samples - self.sample_start()


class Planner:
    """Plans encoder windows, one at a time, over audio that may still be growing: windows of
    `sizes` encoder frames (attention chunks of `chunk`). The first window's slice has `lead`
    virtual frames (before the audio) and its first `8 N - 7` mel frames; every later one has
    the `mel_cache` frames before its `8 N` new ones (some of them before the audio while
    windows are smaller than 2 frames). The encoder's caches restart at `restart`."""

    def __init__(self, config: dict, sizes: list[int], chunk: int):
        self.config = config
        self.sizes, self.chunk = sizes, chunk
        self.left = config["attention_context"][0]
        self.position = 0  # next new mel frame
        self.produced = 0  # encoder frames kept
        self.utterance = 0  # encoder frame where the caches start
        self.first = True

    def next(self, samples: int, ended: bool) -> Window | None:
        """The next window of `samples` audio, if any: while the audio goes on (not `ended`),
        a window of the largest size whose audio has arrived (its last STFT window whole);
        once it ended, the smallest size that holds the remaining frames, else the largest,
        valid up to NeMo's encoded length of the audio."""
        c = self.config
        mel = samples // c["hop_length"]  # NeMo's valid feature frames
        if ended:
            total = subsampled(mel) if mel > 0 else 0
            if self.produced >= total:
                return None
            size = next((s for s in self.sizes if s >= total - self.produced), self.sizes[-1])
        else:
            size = self.sizes[-1]
        frames = c["subsampling"] * size + c["mel_cache"]
        start = -c["lead"] if self.first else self.position - c["mel_cache"]
        mel_valid, valid = frames, size
        if ended:
            mel_valid = min(start + frames, mel) - start
            valid = min(size, subsampled(mel_valid) - c["drop"])
        cached = min(self.left, self.produced - self.utterance)
        window = Window(
            size,
            self.chunk,
            self.produced,
            cached,
            start,
            max(0, -start),
            mel_valid,
            valid,
            c["hop_length"],
            c["n_fft"],
            frames,
        )
        if not ended and window.sample_end() > samples:
            return None
        self.position += frames - c["lead"] if self.first else c["subsampling"] * size
        self.produced += valid
        self.first = False
        return window

    def restart(self, frame: int) -> None:
        """The next window starts at encoder frame `frame` (> 0, at most the frames planned)
        with empty caches."""
        self.position = self.config["subsampling"] * frame - (self.config["lead"] - self.config["mel_cache"])
        self.produced = self.utterance = frame
        self.first = False

    def ready(self, samples: int) -> list[Window]:
        """Windows whose audio has arrived in the first `samples` samples."""
        return list(iter(lambda: self.next(samples, False), None))

    def finish(self, samples: int) -> list[Window]:
        """The windows left once the audio ended at `samples`."""
        return list(iter(lambda: self.next(samples, True), None))


def windows(samples: int, sizes: list[int], config: dict, chunk: int) -> list[Window]:
    """The offline windows that encode `samples` audio (without restarts): their kept frames
    add up to NeMo's encoded length."""
    return Planner(config, sizes, chunk).finish(samples)


class Greedy:
    """NeMo's greedy RNN-T loop (label looping, batch 1) over frames that arrive in pieces: a
    blank advances one frame; a non-blank token is emitted at the current frame and its state
    is kept; after `max_symbols` emissions at one frame, the frame advances by one. One
    `block` call scans up to `decoder_frames` frames to the next emission (the prediction
    network's output only changes at an emission).

    An utterance end (`<EOU>`, `<EOB>`) emitted in attention chunk `c` (of `chunk` frames)
    restarts the utterance at the next chunk: decoding stops there (`restart` gives the
    frame), the decoder state resets, and the encoder restarts its caches. The models are
    trained on single utterances: NeMo's streaming resets them alike after an utterance end,
    and without, they emit nothing more."""

    def __init__(self, model: Nemotron, chunk: int):
        self.model = model
        self.chunk = chunk
        self.label, self.state = model.blank, model.initial_state()
        self.t, self.count, self.last_t = 0, 0, -1
        self.frames: np.ndarray | None = None  # frames from `self.first` on
        self.first = 0
        self.stop: int | None = None  # where the utterance restarts

    def feed(self, enc: np.ndarray) -> list[Token]:
        """Decodes the frames seen so far after appending `enc`, up to a restart; returns the
        new tokens."""
        m = self.model
        self.frames = enc if self.frames is None else np.concatenate([self.frames[self.t - self.first :], enc])
        self.first = self.t
        k = m.decoder_frames
        tokens = []
        while True:
            limit = self.first + len(self.frames)
            if self.stop is not None:
                limit = min(limit, self.stop)
            if self.t >= limit:
                break
            rows = np.zeros((k, self.frames.shape[1]), np.float32)
            n = min(k, limit - self.t)
            rows[:n] = self.frames[self.t - self.first : self.t - self.first + n]
            best, after = m.block(rows, self.label, self.state)
            m.stats.decoder_calls += 1
            emitted = next((i for i in range(n) if best[i] != m.blank), None)
            if emitted is None:
                self.t += n
                continue
            self.t += emitted
            self.count = self.count + 1 if self.last_t == self.t else 1
            self.last_t = self.t
            self.label, self.state = best[emitted], after
            tokens.append(Token(self.label, self.t, 1))
            if self.label in m.boundaries and self.stop is None:
                self.stop = (self.t // self.chunk + 1) * self.chunk
            if self.count >= m.max_symbols:
                self.t += 1
        return tokens

    def restart(self) -> int | None:
        """If decoding reached a restart: resets the decoder, drops the frames from there on
        and returns the frame where the encoder restarts."""
        if self.stop is None or self.t < self.stop:
            return None
        frame, self.stop = self.stop, None
        self.label, self.state = self.model.blank, self.model.initial_state()
        self.t, self.count, self.last_t = frame, 0, -1
        self.frames, self.first = None, frame
        return frame


@dataclass
class Stats:
    windows: int = 0
    decoder_calls: int = 0
    tokens: list[Token] = field(default_factory=list)


class Nemotron:
    """A cache-aware RNN-T package's decoding. Subclasses load the models and implement
    `encode_window` (with the encoder's caches), `initial_state` and `block`."""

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
        self.eou = c["eou"]
        # Utterance ends (`<EOU>`, `<EOB>`: end of a backchannel) close a segment.
        self.boundaries = {t for t in (c["eou"], c["eob"]) if t is not None}
        self.hidden = set(self.tags) | self.boundaries  # not text
        self.stats = Stats()

    # Models ----------------------------------------------------------------------------

    def encode_window(self, window: Window, audio: np.ndarray, prompt: np.ndarray | None) -> np.ndarray:
        """The window's kept encoder frames, `[valid, joint_hidden]`, from `audio` (all the
        audio so far); windows are encoded in order (the encoder carries its caches from one
        to the next; the first window, `frame` 0, ignores them)."""
        raise NotImplementedError

    def initial_state(self):
        raise NotImplementedError

    def block(self, frames: np.ndarray, label: int, state) -> tuple[list[int], object]:
        """The prediction network on `label` with `state`, then the joint on each of the
        `decoder_frames` encoder rows `frames` (zero rows past the encoded frames). Returns
        the best token of each row (blank included) and the prediction network's state
        after `label`."""
        raise NotImplementedError

    # Requests --------------------------------------------------------------------------

    def prompt(self, language: str | None) -> np.ndarray | None:
        """The one-hot language prompt (`None` for models without one): `language` (a code or
        locale of the prompt dictionary) or `auto` (detect)."""
        prompts = self.config["prompts"]
        if not prompts:
            if language is not None and language.split("-")[0] not in self.config["languages"]:
                raise ValueError(f"unsupported language {language!r}")
            return None
        key = language or AUTO
        if key not in prompts:
            raise ValueError(f"unsupported language {language!r}")
        out = np.zeros(self.config["dims"]["num_prompts"], np.float32)
        out[prompts[key]] = 1.0
        return out

    def planner(self) -> Planner:
        """The offline window plan."""
        return Planner(self.config, self.windows_sizes, self.config["attention_context"][1] + 1)

    def windows(self, samples: int) -> list[Window]:
        """The offline windows of `samples` audio (without restarts)."""
        return self.planner().finish(samples)

    def stream_context(self, latency: float | None) -> int:
        """The right context of a stream with `latency` (s): the one whose chunk (right + 1
        frames of 80 ms) is closest, in whole samples, the shorter on ties; `None`: the
        default."""
        c = self.config
        if latency is None:
            return c["stream_default"]
        target = round(latency * self.rate)
        return min(c["streams"], key=lambda right: (abs((right + 1) * self.frame_samples - target), right))

    # Decoding --------------------------------------------------------------------------

    def decode(self, enc: np.ndarray) -> list[Token]:
        """Greedy RNN-T decoding of the encoder frames `enc` (`Greedy`, without restarts)."""
        return Greedy(self, len(enc) + 1).feed(enc)

    def encode(self, planner: Planner, greedy: Greedy, audio: np.ndarray, ended: bool, prompt) -> list[Token]:
        """Encodes and decodes the windows `planner` has for `audio` (restarting the encoder
        where the decoder restarts); returns the new tokens."""
        tokens = []
        while (window := planner.next(len(audio), ended)) is not None:
            tokens += greedy.feed(self.encode_window(window, audio, prompt))
            self.stats.windows += 1
            if (frame := greedy.restart()) is not None:
                planner.restart(frame)
        return tokens

    def tokens(self, audio: np.ndarray, language: str | None = None) -> list[Token]:
        """Every token of `audio` (language tags and utterance ends included), window by
        window."""
        self.stats = Stats()
        planner = self.planner()
        self.stats.tokens = self.encode(planner, Greedy(self, planner.chunk), audio, True, self.prompt(language))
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

    def language(self, requested: str | None, tokens: list[Token]) -> str | None:
        """The transcript's language: the requested one's code, the detected one, or the
        model's only language."""
        if requested is not None:
            return requested.split("-")[0]
        languages = self.config["languages"]
        return self.detected(tokens) or (languages[0] if len(languages) == 1 else None)

    def segments(self, tokens: list[Token], ended: bool) -> tuple[list[Segment], int, bool]:
        """Segments of `tokens` (text tokens and utterance ends) whose end is decided: at an
        utterance end, or at a token whose text ends with `.`, `!` or `?` and that ends a word
        (the next token starts one or is an utterance end, or the audio `ended`). Returns
        them (timed by their text tokens; utterance ends aren't text), the number of tokens
        they consumed and whether one ended at `<EOU>`. The tokens after them are open."""
        segments, first, eou = [], 0, False
        times = self.token_times(tokens)

        def close(end: int) -> None:
            span = [k for k in range(first, end) if tokens[k].id not in self.boundaries]
            ids = [tokens[k].id for k in span]
            text = self.vocab.decode(ids).strip()
            if text:
                segments.append(Segment(times[span[0]][0], times[span[-1]][1], text, ids))

        for k, token in enumerate(tokens):
            if token.id in self.boundaries:
                close(k + 1)
                first, eou = k + 1, eou or token.id == self.eou
                continue
            text = self.vocab.decode([token.id])
            if not (text and text[-1] in SENTENCE_END):
                continue
            following = tokens[k + 1] if k + 1 < len(tokens) else None
            if following is None and not ended:
                break  # undecided until the next token or the end of the audio
            if following is None or following.id in self.boundaries or self.vocab.starts_word(following.id):
                close(k + 1)
                first = k + 1
        if ended and first < len(tokens):
            close(len(tokens))
            first = len(tokens)
        return segments, first, eou

    def text_tokens(self, tokens: list[Token]) -> list[Token]:
        """`tokens` without language tags; utterance ends stay as segment boundaries."""
        return [t for t in tokens if t.id not in self.hidden or t.id in self.boundaries]

    def transcribe(self, audio: np.ndarray, language: str | None = None, timestamps: bool = False) -> Transcript:
        """Transcribes `audio` (16 kHz) in `language` (or detected). Language tags and
        end-of-utterance tokens are not text. With `timestamps`, one segment per sentence or
        utterance, timed by its tokens; without, one segment for the whole audio."""
        all_tokens = self.tokens(audio, language)
        tokens = self.text_tokens(all_tokens)
        if timestamps:
            segments = self.segments(tokens, ended=True)[0]
        else:
            ids = [t.id for t in tokens if t.id not in self.boundaries]
            text = self.vocab.decode(ids).strip()
            segments = [Segment(0.0, len(audio) / self.rate, text, ids)] if text else []
        text = " ".join(s.text for s in segments)
        return Transcript(text=text, language=self.language(language, all_tokens), segments=segments)

    def stream(self, language: str | None = None, latency: float | None = None) -> Stream:
        return Stream(self, language, latency)


@dataclass
class Update:
    """What a `Stream.push` changed (`transcribe_core::StreamUpdate`)."""

    committed: list[Segment]
    tentative: list[Segment]
    end_of_utterance: bool
    language: str | None


class Stream:
    """A stream: windows of one attention chunk (the stream's lookahead), encoded as their audio
    arrives and decoded at once. RNN-T tokens are never revised, so a sentence segment is
    committed once its end is decided (`Nemotron.segments`), and the tokens after it are the
    tentative segment."""

    def __init__(self, model: Nemotron, language: str | None, latency: float | None):
        self.model = model
        self.requested = language
        self.prompt = model.prompt(language)
        chunk = model.stream_context(latency) + 1
        self.planner = Planner(model.config, [chunk], chunk)
        model.stats = Stats()
        self.greedy = Greedy(model, chunk)
        self.audio = np.zeros(0, np.float32)
        self.all: list[Token] = []  # every token so far
        self.open: list[Token] = []  # text tokens after the committed segments
        self.committed: list[Segment] = []

    def _encode(self, ended: bool) -> None:
        new = self.model.encode(self.planner, self.greedy, self.audio, ended, self.prompt)
        self.all += new
        self.open += self.model.text_tokens(new)

    def _update(self, ended: bool) -> Update:
        segments, consumed, eou = self.model.segments(self.open, ended)
        self.open = self.open[consumed:]
        self.committed += segments
        tentative = self.model.segments(self.open, ended=True)[0] if self.open else []
        return Update(segments, tentative, eou, self.model.language(self.requested, self.all))

    def push(self, samples: np.ndarray) -> Update:
        self.audio = np.concatenate([self.audio, samples.astype(np.float32)])
        self._encode(ended=False)
        return self._update(ended=False)

    def finish(self) -> Transcript:
        self._encode(ended=True)
        self._update(ended=True)
        text = " ".join(s.text for s in self.committed)
        language = self.model.language(self.requested, self.all)
        return Transcript(text=text, language=language, segments=self.committed)
