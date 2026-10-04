"""Long-form splitting rules of the Python Whisper decoder (same cases as the Rust
`whisper::segments` tests), and its prompt with and without a prompt model."""

from __future__ import annotations

import numpy as np

from transcribe_models.decode.whisper import TIME_PRECISION, Whisper, split_window

TB = 1000


def ts(seconds: float) -> int:
    return TB + round(seconds / TIME_PRECISION)


def test_complete_window_is_consumed() -> None:
    tokens = [ts(0.0), 1, 2, ts(1.0), ts(1.0), 3, ts(2.5)]
    pieces, advance = split_window(tokens, TB, 300 / 100, 3000)
    assert advance == 3000
    assert pieces == [(3.0, 4.0, [ts(0.0), 1, 2, ts(1.0)]), (4.0, 5.5, [ts(1.0), 3, ts(2.5)])]


def test_cut_off_speech_is_decoded_again() -> None:
    pieces, advance = split_window([ts(0.0), 1, ts(1.2), ts(1.2), 2, 3], TB, 0.0, 3000)
    assert pieces == [(0.0, 1.2, [ts(0.0), 1, ts(1.2)])]
    assert advance == 120


def test_window_without_pairs_is_one_segment() -> None:
    assert split_window([ts(0.0), 1, 2, ts(4.0)], TB, 0.0, 2500) == ([(0.0, 4.0, [ts(0.0), 1, 2, ts(4.0)])], 2500)
    assert split_window([1, 2], TB, 1.0, 2500) == ([(1.0, 26.0, [1, 2])], 2500)
    assert split_window([], TB, 0.0, 3000) == ([(0.0, 30.0, [])], 3000)


class FakeWhisper(Whisper):
    """Decoding without models: `step` and `prompt_block` record their calls; the
    `<|startoftranscript|>` logits pick German, every last logits end the window."""

    def __init__(self, prompt_tokens: int | None):
        self.config = {"multilingual": True, "languages": {"de": 20, "en": 21}, "decoder_positions": 16}
        if prompt_tokens:
            self.config["prompt_tokens"] = prompt_tokens
        self.tokens = {"sot": 10, "eot": 11, "transcribe": 12, "translate": 13, "no_timestamps": 14}
        self.tokens |= {"no_speech": 15, "timestamp_begin": 50}
        self.dims = {"n_vocab": 60, "n_text_ctx": 16}
        self.suppress = self.suppress_first = np.zeros(60)
        self.calls: list[tuple] = []

    def logits(self, best: int) -> np.ndarray:
        logits = np.zeros(60, np.float32)
        logits[best] = 1.0
        return logits

    def step(self, token: int, offset: int, cross) -> np.ndarray:
        self.calls.append(("step", token, offset))
        return self.logits(20 if token == self.tokens["sot"] else self.tokens["eot"])

    def prompt_block(self, tokens: list[int], cross):
        self.calls.append(("block", *tokens))
        return self.logits(20), self.logits(self.tokens["eot"])


def test_prompt_block_detects_the_language_from_its_first_position() -> None:
    model = FakeWhisper(3)
    window = model.decode(None, None, "transcribe", 4)
    assert window.language == "de"
    # English assumed, German detected: the block again, then `<|notimestamps|>` stepped.
    assert model.calls == [("block", 10, 21, 12), ("block", 10, 20, 12), ("step", 14, 3)]
    model = FakeWhisper(3)
    model.decode(None, "en", "transcribe", 4, timestamps=True)
    # The language given and timestamps on: the block is the whole prompt (the sampler's
    # forced first timestamp is then stepped at offset 3).
    assert model.calls[0] == ("block", 10, 21, 12)
    assert [call for call in model.calls if call[0] == "block"] == [("block", 10, 21, 12)]
    assert model.calls[1][2] == 3


def test_without_a_prompt_model_the_prompt_is_stepped() -> None:
    model = FakeWhisper(None)
    window = model.decode(None, None, "transcribe", 4)
    assert window.language == "de"
    assert model.calls == [("step", 10, 0), ("step", 20, 1), ("step", 12, 2), ("step", 14, 3)]
