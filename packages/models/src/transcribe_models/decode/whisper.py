"""Whisper decoding on the host, independent of how the models run: windows, prompts,
language detection, Whisper's sampling rules, and long-form segments. `Whisper` leaves
encoding a window and one decoder step to a subclass (`transcribe_models.whisper.Whisper`,
on Core ML); it mirrors `transcribe_model_darwin::Whisper`
(`packages/model-darwin/src/whisper`) step for step, as specified in
`packages/model-darwin/docs/spec/whisper-decoding.md`.

The Rust tests reproduce the transcripts this decoder produces (`reference.json`), so any
change to the decoding rules must be made in both places.
"""

from __future__ import annotations

import base64
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from transcribe_models import manifest as manifests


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


# `max_initial_timestamp` (1.0 s) in timestamp steps of 0.02 s.
MAX_INITIAL_TIMESTAMP = 50


def _logsumexp(x: np.ndarray) -> float:
    m = float(np.max(x))
    if m == -math.inf:
        return -math.inf
    return m + math.log(float(np.sum(np.exp(x - m))))


@dataclass
class SamplerState:
    """Tokens sampled, the last and penultimate (-1 if none), the last timestamp (-1)."""

    n: int = 0
    last: int = -1
    penultimate: int = -1
    last_timestamp: int = -1

    def after(self, token: int, timestamp_begin: int) -> SamplerState:
        """The state after sampling `token`."""
        last_timestamp = token if token >= timestamp_begin else self.last_timestamp
        return SamplerState(self.n + 1, token, self.last, last_timestamp)


def sample(
    tokens: dict,
    logits: np.ndarray,
    bias: np.ndarray,
    timestamps: bool,
    s: SamplerState,
    max_initial_timestamp: int = MAX_INITIAL_TIMESTAMP,
) -> tuple[int, float]:
    """Greedy choice of the next token and its log-probability, as `whisper.decode` with
    temperature 0, computed in float64: `logits` plus `bias` (`SuppressTokens`, and
    `SuppressBlank` on the first step) and with `timestamps` the rules of
    `ApplyTimestampRules`: `<|notimestamps|>` is suppressed; timestamps come in pairs (after
    one, a timestamp or EOT must follow; after two, or a lone first one, text or EOT);
    timestamps never decrease (and a segment cannot end where it started); the first token
    is a timestamp of at most `max_initial_timestamp`; and if the timestamp tokens together
    are likelier than the best text token, a timestamp is forced. The first highest score
    wins ties; the log-probability is taken after the rules, as `GreedyDecoder` sums it."""
    tb, eot = tokens["timestamp_begin"], tokens["eot"]
    scores = logits.astype(np.float64) + bias
    if timestamps:
        ids = np.arange(len(scores))
        is_timestamp = ids >= tb
        last_was = s.n >= 1 and s.last >= tb
        penultimate_was = s.n < 2 or s.penultimate >= tb
        masked = ids == tokens["no_timestamps"]
        if last_was and penultimate_was:
            masked |= is_timestamp
        if last_was and not penultimate_was:
            masked |= ids < eot
        if s.last_timestamp >= 0:
            lower = s.last_timestamp if last_was and not penultimate_was else s.last_timestamp + 1
            masked |= is_timestamp & (ids < lower)
        if s.n == 0:
            masked |= ~is_timestamp | (ids > tb + max_initial_timestamp)
        scores[masked] = -np.inf
        logprobs = scores - _logsumexp(scores)
        if _logsumexp(logprobs[tb:]) > np.max(logprobs[:tb]):
            scores[:tb] = -np.inf
    token = int(np.argmax(scores))
    return token, float(scores[token] - _logsumexp(scores))


# The language a prompt block assumes when it has to detect one (REC-0031).
GUESSED_LANGUAGE = "en"


class Whisper:
    """A Whisper package's decoding. Subclasses load the models and implement `encode` (one
    window) and `step` (one token)."""

    def __init__(self, directory: Path, short_windows: bool = True):
        self.directory = Path(directory)
        manifest = manifests.read(self.directory)
        self.name = manifest["name"]
        self.config = json.loads((self.directory / manifest["config"]["path"]).read_text())
        self.vocab = Vocab(self.directory / manifest["vocabulary"]["path"])
        self.dims = self.config["dims"]
        self.tokens = self.config["tokens"]
        # Encode short windows at the shortest length the package has that holds them.
        self.short_windows = short_windows
        self.buckets = self.config["audio_buckets"] if short_windows else [self.config["chunk_samples"]]
        self.suppress = np.zeros(self.dims["n_vocab"])
        self.suppress[self.config["suppress_tokens"]] = -np.inf
        self.suppress_first = self.suppress.copy()
        self.suppress_first[self.config["suppress_blank"]] = -np.inf

    @property
    def multilingual(self) -> bool:
        return self.config["multilingual"]

    def languages(self) -> list[str]:
        return sorted(self.config["languages"]) if self.multilingual else ["en"]

    # Models ----------------------------------------------------------------------------

    def encode(self, window: np.ndarray):
        """Encodes one window (zero-padded to the shortest of `self.buckets` that holds it,
        30 s at most); returns what `step` needs to attend to it."""
        raise NotImplementedError

    def step(self, token: int, offset: int, cross) -> np.ndarray:
        """Decodes `token` at `offset` against the encoded window `cross`; returns the
        logits, `[n_vocab]` float32."""
        raise NotImplementedError

    def prompt_block(self, tokens: list[int], cross) -> tuple[np.ndarray, np.ndarray] | None:
        """Decodes `tokens` at offsets 0 to len - 1 in one call (packages with a prompt model,
        `config["prompt_tokens"]` long); returns the logits of the first and the last position,
        or None without a prompt model."""
        return None

    # Decoding --------------------------------------------------------------------------

    def best_language(self, logits: np.ndarray) -> str:
        """Most likely language token in `logits` after `<|startoftranscript|>`."""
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
        self,
        cross,
        language: str | None,
        task: str,
        max_tokens: int,
        timestamps: bool = False,
        margins: bool = False,
    ) -> Window:
        """Prompts (in one call with a prompt block, else token by token; on a multilingual
        model without a `language`, the `<|startoftranscript|>` logits pick it), then decodes
        greedily with `sample` (`SuppressTokens`, `SuppressBlank`, and `ApplyTimestampRules`
        if `timestamps`)."""
        n = self.config.get("prompt_tokens") if self.multilingual else None
        guess = language or GUESSED_LANGUAGE
        prompt = self.prompt(guess, task, timestamps)
        block = self.prompt_block(prompt[:n], cross) if n else None
        if block is not None:
            # REC-0031: detecting the language, the block assumes `GUESSED_LANGUAGE`; its first
            # position doesn't see the later tokens, so its logits are those of
            # `<|startoftranscript|>`, and the block runs again if they pick another language.
            first, logits = block
            if language is None:
                language = self.best_language(first)
                if language != guess:
                    prompt = self.prompt(language, task, timestamps)
                    _, logits = self.prompt_block(prompt[:n], cross)
            for offset, token in enumerate(prompt[n:], n):
                logits = self.step(token, offset, cross)
        else:
            sot = self.tokens["sot"]
            first = self.step(sot, 0, cross)
            if language is None and self.multilingual:
                language = self.best_language(first)
            language = language or "en"
            prompt = self.prompt(language, task, timestamps)
            logits = first
            for offset, token in enumerate(prompt[1:], 1):
                logits = self.step(token, offset, cross)
        window = Window(language=language, tokens=[])
        e = np.exp(first.astype(np.float64) - first.max())
        window.no_speech_prob = float(e[self.tokens["no_speech"]] / e.sum())
        offset = len(prompt)
        positions = self.config.get("decoder_positions", self.dims["n_text_ctx"])
        max_tokens = min(max_tokens, positions - offset)
        state = SamplerState()
        while len(window.tokens) < max_tokens:
            bias = self.suppress_first if not window.tokens else self.suppress
            token, logprob = sample(self.tokens, logits, bias, timestamps, state)
            window.sum_logprob += logprob
            if margins:
                top2 = np.sort(logits.astype(np.float64) + bias)[-2:]
                window.margins.append(float(top2[1] - top2[0]))
            if token == self.tokens["eot"]:
                break
            window.tokens.append(token)
            state = state.after(token, self.tokens["timestamp_begin"])
            if len(window.tokens) == max_tokens:
                break
            logits = self.step(token, offset, cross)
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
        return self.decode(cross, language, task, max_tokens or self.config["max_tokens"], timestamps, margins)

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
