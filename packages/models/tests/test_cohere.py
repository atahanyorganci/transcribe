"""Cohere Transcribe: the host-side rules of the Python decoder (`decode.cohere`): the
reference's chunking of long audio, the vocabulary (byte fallback, special tokens), the
prompt and the greedy loop's stopping, and the transcript's text."""

from __future__ import annotations

import numpy as np
import pytest

from transcribe_models.decode.cohere import Cohere, Vocab, chunks

CONFIG = {
    "sample_rate": 16_000,
    "max_clip": 560_000,
    "search": 80_000,
    "energy_window": 1_600,
    "eos": 3,
    "special_tokens": [0, 1, 2, 3],
    "prompts": {"en": [5, 6], "ja": [5, 7]},
    "default_language": "en",
    "no_space_languages": ["ja", "zh"],
    "dims": {"dec_positions": 8},
    "audio_buckets": [160_000, 320_000, 560_000],
}


def test_chunks_follow_the_reference() -> None:
    # The Rust decoder's tests check the same cases.
    assert chunks(np.full(480_000, 0.5, np.float32), CONFIG) == [(0, 480_000)]  # 30 s: one chunk
    assert chunks(np.full(992_000, 0.5, np.float32), CONFIG) == [(0, 480_000), (480_000, 992_000)]
    speech = np.full(992_000, 0.5, np.float32)
    speech[520_000:521_600] = 0.0
    assert chunks(speech, CONFIG)[0] == (0, 520_000)
    # Long audio: every chunk at most 35 s, the last one whatever is left.
    long = np.random.default_rng(0).standard_normal(16_000 * 100).astype(np.float32)
    plan = chunks(long, CONFIG)
    assert plan[0][0] == 0 and plan[-1][1] == len(long)
    assert all(b - a <= 560_000 for a, b in plan) and all(p[1] == q[0] for p, q in zip(plan, plan[1:], strict=False))


def test_vocab_decodes_byte_fallback_and_skips_special_tokens() -> None:
    vocab = Vocab(["<unk>", "<|en|>", "\u2581", "<0xD0>", "<0x9F>", "<0xE3>", "x"], {0, 1})
    assert vocab.decode([1, 2, 3, 4, 6]).strip() == "Пx"
    assert vocab.decode([0, 6]) == "x"
    assert vocab.decode([6, 5]) == "x\ufffd"


class Scripted(Cohere):
    """The host loop with scripted logits: each chunk emits `script` then end-of-text."""

    def __init__(self, pieces: list[str], script: list[int]):
        self.config = CONFIG
        self._setup(pieces)
        self.script = script
        self.steps: list[tuple[int, int]] = []

    def encode(self, samples):
        self.position = 0

    def step(self, token, offset):
        self.steps.append((token, offset))
        logits = np.zeros(16, np.float32)
        if offset >= len(CONFIG["prompts"]["en"]) - 1:
            index = offset - (len(CONFIG["prompts"]["en"]) - 1)
            logits[self.script[index] if index < len(self.script) else CONFIG["eos"]] = 1.0
        return logits


def test_greedy_loop_and_transcript() -> None:
    pieces = ["<unk>", "<s>", "<pad>", "<eos>", "x", "<p>", "<en>", "<ja>", "\u2581a", "b"]
    model = Scripted(pieces, [8, 9])
    transcript = model.transcribe(np.zeros(16_000, np.float32))
    assert transcript.language == "en" and transcript.text == "ab"
    # The prompt token by token from offset 0, then the tokens until end-of-text.
    assert model.steps == [(5, 0), (6, 1), (8, 2), (9, 3)]
    assert [(s.start, s.end, s.tokens) for s in transcript.segments] == [(0.0, 1.0, [8, 9])]
    # The last decoder position ends a chunk without end-of-text.
    model = Scripted(pieces, [9] * 20)
    assert model.transcribe(np.zeros(16_000, np.float32)).segments[0].tokens == [9] * 7
    with pytest.raises(ValueError):
        model.transcribe(np.zeros(16_000, np.float32), language="xx")


def test_chunk_texts_join_without_spaces_in_japanese() -> None:
    model = Scripted(["<unk>", "<s>", "<pad>", "<eos>", "x", "<p>", "<en>", "<ja>", "\u2581a", "b"], [8, 9])
    audio = np.full(992_000, 0.5, np.float32)
    assert model.transcribe(audio).text == "ab ab"
    japanese = model.transcribe(audio, language="ja")
    assert japanese.text == "abab" and japanese.language == "ja"
