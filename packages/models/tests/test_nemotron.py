"""Nemotron: the host's greedy RNN-T loop (`decode.nemotron.Nemotron.decode`) against NeMo's
label looping (batch 1) on random tiny models, the window plan against NeMo's encoded
length, and the host-side rules (prompts, language tags, segments)."""

from __future__ import annotations

import numpy as np
import pytest

from test_parakeet import BLANK, LAYERS, H, TinyModel, nemo_label_looping
from transcribe_models.decode.nemotron import Nemotron, Window, subsampled, windows
from transcribe_models.decode.parakeet import Token

CONFIG = {
    "sample_rate": 16_000,
    "hop_length": 160,
    "n_fft": 512,
    "subsampling": 8,
    "mel_cache": 9,
    "lead": 16,
    "drop": 2,
    "windows": [98, 196, 392],
    "blank": BLANK,
    "max_symbols": 10,
    "decoder_frames": 4,
    "dims": {"num_prompts": 8},
    "prompts": {"en": 0, "en-US": 0, "de": 3, "de-DE": 3, "auto": 7},
    "language_tags": {"4": "en", "5": "de"},
}


class RnntModel(TinyModel):
    """`TinyModel` as an RNN-T: the joint has no duration head, so NeMo's TDT label looping
    with the single duration 0 is its RNN-T label looping (a blank advances one frame)."""

    def joint_decision(self, frame, g):
        token, _ = super().joint_decision(frame, g)
        return token, 0


class TinyNemotron(Nemotron):
    def __init__(self, model: TinyModel | None = None, max_symbols: int = 10, pieces: list[str] | None = None):
        self.config = dict(CONFIG, max_symbols=max_symbols)
        self._setup(pieces or ["<unk>", "▁a", "b", ".", "<en-US>", "<de-DE>"])
        self.model = model

    def initial_state(self):
        return np.zeros((LAYERS, H)), np.zeros((LAYERS, H))

    def block(self, frames, label, state):
        g, h, c = self.model.predict(label, *state)
        return [self.model.joint_decision(frame, g)[0] for frame in frames], (h, c)


@pytest.mark.parametrize("decoder_frames", [1, 3, 8])
@pytest.mark.parametrize("max_symbols", [1, 2, 10])
def test_host_loop_equals_nemo_label_looping(max_symbols: int, decoder_frames: int) -> None:
    emitted = repeated = 0
    for seed in range(40):
        m = RnntModel(seed)
        rng = np.random.default_rng(2000 + seed)
        frames = int(rng.integers(1, 25))
        enc = rng.standard_normal((frames, 5)) * 2
        expected = [(token, frame) for token, frame, _ in nemo_label_looping(m, enc, frames, max_symbols)]
        model = TinyNemotron(m, max_symbols)
        model.decoder_frames = decoder_frames
        tokens = model.decode(enc)
        assert [(t.id, t.frame) for t in tokens] == expected, seed
        emitted += len(expected)
        repeated += sum(1 for a, b in zip(expected, expected[1:], strict=False) if a[1] == b[1])
    # Several tokens at one frame where max_symbols allows it: the rule is exercised.
    assert emitted > 100 and (repeated > 20 or max_symbols == 1)


def test_windows_add_up_to_nemos_encoded_length() -> None:
    sizes = CONFIG["windows"]
    for samples in [160, 320, 1279, 1280, 16_000, 112_000, 176_000, 160 * 785, 160 * 3136, 160 * 3137, 991_234]:
        plan = windows(samples, sizes, CONFIG)
        assert sum(w.valid for w in plan) == subsampled(samples // 160), samples
        first = plan[0]
        assert first.start == -16 and first.lead == 16
        position = 8 * first.size - 7
        for w in plan[1:]:
            assert w.lead == 0 and w.start == position - 9
            position += 8 * w.size
        assert all(w.valid == w.size for w in plan[:-1])
        # The last window is the smallest that holds the rest.
        assert plan[-1].size == next((s for s in sizes if s >= plan[-1].valid), sizes[-1])
    assert windows(159, sizes, CONFIG) == []


def test_window_audio_slices() -> None:
    w = windows(16_000, CONFIG["windows"], CONFIG)[0]
    audio = np.arange(1, 16_001, dtype=np.float32)
    sliced = w.audio(audio)
    assert len(sliced) == 160 * (8 * w.size + 9 - 1) + 513
    first = -w.sample_start()  # the slice index of sample 0
    assert first == 160 * 16 + 257
    assert (sliced[:first] == 0).all() and sliced[first] == 1 and sliced[first + 15_999] == 16_000
    assert (sliced[first + 16_000 :] == 0).all() and w.end(16_000) == first + 16_000


def test_prompts_and_language_tags() -> None:
    m = TinyNemotron()
    assert m.prompt("de").argmax() == 3 and m.prompt("de-DE").argmax() == 3 and m.prompt(None).argmax() == 7
    with pytest.raises(ValueError):
        m.prompt("xx")
    tags = [Token(4, 0, 1), Token(5, 1, 1), Token(5, 2, 1), Token(4, 3, 1)]
    assert m.detected(tags) == "en"  # tie: the first
    assert m.detected(tags + [Token(5, 4, 1)]) == "de"
    assert m.detected([Token(1, 0, 1)]) is None


def test_transcribe_drops_tags_and_splits_sentences() -> None:
    m = TinyNemotron()
    # "a b. <en-US> a. <en-US>": two sentences.
    stream = [Token(1, 2, 1), Token(2, 3, 1), Token(3, 4, 1), Token(4, 4, 1), Token(1, 9, 1), Token(3, 10, 1)]
    stream.append(Token(4, 10, 1))
    m.tokens = lambda audio, language=None: stream
    detected = m.transcribe(np.zeros(16_000, np.float32), timestamps=True)
    assert detected.language == "en" and detected.text == "ab. a."
    assert [(s.start, s.end, s.text) for s in detected.segments] == [(0.16, 0.4, "ab."), (0.72, 0.88, "a.")]
    given = m.transcribe(np.zeros(16_000, np.float32), language="de-DE")
    assert given.language == "de" and [(s.start, s.end, s.text) for s in given.segments] == [(0.0, 1.0, "ab. a.")]
    assert all(4 not in s.tokens for s in detected.segments + given.segments)


def test_window_is_hashable_plan_data() -> None:
    assert Window(98, -16, 16, 100, 10, 160, 512, 793) == Window(98, -16, 16, 100, 10, 160, 512, 793)
