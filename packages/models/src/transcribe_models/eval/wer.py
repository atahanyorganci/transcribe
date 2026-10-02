"""Word error rate with Whisper's text normalization (character error rate for languages
written without spaces between words), and bootstrap confidence intervals."""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass


def normalizer(language: str) -> Callable[[str], str]:
    """Whisper's normalizers: `EnglishTextNormalizer` for English (spelling, numbers,
    contractions), `BasicTextNormalizer` otherwise."""
    from whisper.normalizers import BasicTextNormalizer, EnglishTextNormalizer

    return EnglishTextNormalizer() if language == "en" else BasicTextNormalizer()


@dataclass
class Errors:
    words: int = 0
    substitutions: int = 0
    deletions: int = 0
    insertions: int = 0

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def wer(self) -> float:
        return self.errors / self.words if self.words else 0.0

    def __add__(self, other: Errors) -> Errors:
        return Errors(
            self.words + other.words,
            self.substitutions + other.substitutions,
            self.deletions + other.deletions,
            self.insertions + other.insertions,
        )


# Scored by characters, as their benchmarks are (FLEURS CER): written without spaces.
CHARACTER_LANGUAGES = {"ja", "zh", "ko"}


def errors(reference: str, hypothesis: str, language: str = "en") -> Errors:
    """Word errors of one normalized pair; character errors (spaces dropped) for
    `CHARACTER_LANGUAGES`."""
    import jiwer

    if language in CHARACTER_LANGUAGES:
        ref, hyp = list("".join(reference.split())), list("".join(hypothesis.split()))
    else:
        ref, hyp = reference.split(), hypothesis.split()
    if not ref:
        return Errors(0, 0, 0, len(hyp))
    if not hyp:
        return Errors(len(ref), 0, len(ref), 0)
    o = jiwer.process_words(" ".join(ref), " ".join(hyp))
    return Errors(len(ref), o.substitutions, o.deletions, o.insertions)


def total(items: list[Errors]) -> Errors:
    return sum(items, Errors())


def bootstrap_delta(a: list[Errors], b: list[Errors], samples: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """Corpus WER of `a` minus `b` over the same utterances, with a 95 % bootstrap interval
    (utterances resampled with replacement)."""
    assert len(a) == len(b) and a
    delta = total(a).wer - total(b).wer
    rng = random.Random(seed)
    n = len(a)
    deltas = []
    for _ in range(samples):
        idx = [rng.randrange(n) for _ in range(n)]
        words = sum(a[i].words for i in idx) or 1
        deltas.append(sum(a[i].errors - b[i].errors for i in idx) / words)
    deltas.sort()
    return delta, deltas[int(0.025 * samples)], deltas[int(0.975 * samples) - 1]
