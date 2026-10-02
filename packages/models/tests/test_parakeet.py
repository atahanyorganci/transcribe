"""Parakeet: the host's greedy TDT loop (`decode.parakeet.Parakeet.decode`) against a
literal translation of NeMo's label looping (batch 1) on random tiny models, and the
host-side rules of the Python decoder (vocabulary, chunks, words, token times)."""

from __future__ import annotations

import numpy as np
import pytest

from transcribe_models.decode.parakeet import Chunk, Parakeet, Token, Vocab, quietest

H, J, V, DURATIONS, LAYERS = 6, 5, 6, (0, 1, 2), 2  # pred_hidden, joint_hidden, vocab, durations
BLANK = V


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


class TinyModel:
    """A random prediction network (embedding, LSTM layers) and joint, in NumPy float64."""

    def __init__(self, seed: int):
        rng = np.random.default_rng(seed)
        self.embed = rng.standard_normal((V + 1, H))
        self.embed[BLANK] = 0  # blank embeds to zeros
        self.lstm = [(rng.standard_normal((4 * H, 2 * H)), rng.standard_normal(4 * H)) for _ in range(LAYERS)]
        self.pred = (rng.standard_normal((J, H)), rng.standard_normal(J))
        self.joint = (rng.standard_normal((V + 1 + len(DURATIONS), J)) * 2, rng.standard_normal(V + 1 + len(DURATIONS)))

    def predict(self, label: int, h: np.ndarray, c: np.ndarray):
        """The prediction network on `label`: its output projected by the joint, and the
        LSTM state after it."""
        x, hs, cs = self.embed[label], [], []
        for layer, (w, b) in enumerate(self.lstm):
            i, f, g, o = np.split(w @ np.concatenate([x, h[layer]]) + b, 4)
            c_new = sigmoid(f) * c[layer] + sigmoid(i) * np.tanh(g)
            x = sigmoid(o) * np.tanh(c_new)
            hs.append(x)
            cs.append(c_new)
        return self.pred[0] @ x + self.pred[1], np.stack(hs), np.stack(cs)

    def joint_decision(self, frame: np.ndarray, g: np.ndarray) -> tuple[int, int]:
        logits = self.joint[0] @ np.maximum(frame + g, 0) + self.joint[1]
        return int(logits[: BLANK + 1].argmax()), DURATIONS[int(logits[BLANK + 1 :].argmax())]


def nemo_label_looping(m: TinyModel, enc: np.ndarray, length: int, max_symbols: int) -> list[tuple[int, int, int]]:
    """NeMo `tdt_label_looping.torch_impl` for batch 1, statement for statement (without
    fusion models): `(token, frame, duration)` of every emitted token."""
    hyps = []
    last_nb_timestamp, last_nb_timestamp_lasts = -1, 0
    last_timestamp = max(length - 1, 0)
    t = 0
    safe_t = min(t, last_timestamp)
    active = t < length
    h = c = np.zeros((LAYERS, H))
    g, h, c = m.predict(BLANK, h, c)

    while active:
        active_prev = active
        label, duration = m.joint_decision(enc[safe_t], g)
        if label == BLANK and duration == 0:
            duration = 1
        t_label = t
        t += duration
        safe_t = min(t, last_timestamp)
        active = t < length
        advance = active and label == BLANK
        while advance:
            t_label = t
            label, duration = m.joint_decision(enc[safe_t], g)
            if label == BLANK and duration == 0:
                duration = 1
            t += duration
            safe_t = min(t, last_timestamp)
            active = t < length
            advance = active and label == BLANK
        found = active_prev and label != BLANK
        if found:
            hyps.append((label, t_label, duration))
            last_nb_timestamp_lasts = last_nb_timestamp_lasts + 1 if last_nb_timestamp == t_label else 1
            last_nb_timestamp = t_label
            g, h, c = m.predict(label, h, c)
        force = active and label != BLANK and last_nb_timestamp_lasts >= max_symbols and last_nb_timestamp == t
        if force:
            t += 1
            safe_t = min(t, last_timestamp)
            active = t < length
    return hyps


class TinyParakeet(Parakeet):
    """The host loop with a step of `TinyModel`, as the Core ML decoder computes one: the
    prediction network on the label, then the joint on the frame."""

    def __init__(self, model: TinyModel, max_symbols: int):
        self.model, self.blank, self.max_symbols = model, BLANK, max_symbols
        self.stats = type("Stats", (), {"decoder_calls": 0})()

    def initial_state(self):
        return np.zeros((LAYERS, H)), np.zeros((LAYERS, H))

    def step(self, frame, label, state):
        g, h, c = self.model.predict(label, *state)
        token, duration = self.model.joint_decision(frame, g)
        return token, duration, (h, c)


@pytest.mark.parametrize("max_symbols", [1, 2, 10])
def test_host_loop_equals_nemo_label_looping(max_symbols: int) -> None:
    emitted = zero_duration = 0
    for seed in range(40):
        m = TinyModel(seed)
        rng = np.random.default_rng(1000 + seed)
        frames = int(rng.integers(1, 25))
        length = int(rng.integers(1, frames + 1))  # padded encoder output
        enc = rng.standard_normal((frames, J)) * 2
        expected = nemo_label_looping(m, enc, length, max_symbols)
        tokens = TinyParakeet(m, max_symbols).decode(Chunk(enc, length))
        assert [(t.id, t.frame, t.duration) for t in tokens] == expected, seed
        emitted += len(expected)
        zero_duration += sum(1 for _, _, duration in expected if duration == 0)
    # The cases emit tokens without advancing, which the max_symbols rule governs.
    assert emitted > 100 and zero_duration > 10


def test_vocab_decodes_like_sentencepiece(tmp_path) -> None:
    path = tmp_path / "vocab.sentencepiece"
    path.write_text("<unk>\n\u2581the\nre\n\u2581.\n,\n", encoding="utf-8")
    vocab = Vocab(path)
    assert vocab.decode([1, 2]) == "there"
    assert vocab.decode([1, 1, 4]) == "the the,"
    assert vocab.decode([3]) == "."
    assert vocab.decode([0, 2]) == " \u2047 re"
    assert vocab.decode([1, 0, 2]) == "the \u2047 re"
    assert vocab.starts_word(1) and not vocab.starts_word(2)


def host_only(pieces: list[str], tmp_path) -> Parakeet:
    """A `Parakeet` with config and vocabulary but no graphs, for the host-side rules."""
    path = tmp_path / "vocab.sentencepiece"
    path.write_text("".join(f"{p}\n" for p in pieces), encoding="utf-8")
    p = Parakeet.__new__(Parakeet)
    p.vocab = Vocab(path)
    p.config = {"chunk_overlap": 15 * 16000, "hop_length": 160}
    p.buckets = [5 * 16000, 120 * 16000]
    p.rate = 16000
    p.frame_samples = 1280
    p.punctuation = {",", "."}
    return p


def test_chunks(tmp_path) -> None:
    """The same cases as the Rust unit tests (`parakeet::tests`), which must agree."""
    p = host_only(["<unk>"], tmp_path)
    assert p.chunks(np.zeros(100, np.float32)) == [(0, 100, 0, 100)]
    loud = np.full(988_000, 0.5, np.float32)
    # No quieter point: each chunk starts at the first window of the half-overlap before
    # its planned start (22.5 s after the previous one).
    chunks = p.chunks(loud, 30 * 16000)
    assert [c[0] for c in chunks] == [0, 300_200, 600_400]
    assert [c[1] for c in chunks] == [420_000, 720_200, 988_000]
    for a, b in zip(chunks, chunks[1:], strict=False):
        assert a[3] == b[2] == (b[0] + a[1]) // 2
    assert chunks[-1][3] == 988_000
    speech = loud.copy()
    speech[340_000:341_000] = 0.0
    speech[430_000:431_000] = 0.0
    chunks = p.chunks(speech, 30 * 16000)
    assert 340_000 <= chunks[1][0] < 341_000
    assert chunks[0][1] == 430_240
    assert p.chunks(np.zeros(10**7, np.float32), 10**9)[0][1] <= 120 * 16000  # at most the largest bucket


def test_quietest() -> None:
    x = np.ones(4000, np.float32)
    x[2000:2500] = 0.1
    assert quietest(x, 0, 3000) == 2080 + 200
    assert quietest(x, 0, 100) == 200
    assert quietest(x, 50, 10) == 50
    assert quietest(x[:300], 0, 100) == 0


def test_words_and_token_times(tmp_path) -> None:
    p = host_only(["<unk>", "\u2581He", "llo", "\u2581you", ",", "\u2581there", "."], tmp_path)
    tokens = [Token(1, 2, 2), Token(2, 4, 1), Token(4, 9, 3), Token(3, 10, 2), Token(5, 12, 4), Token(6, 30, 1)]
    words = p.words(tokens)
    assert [[t.id for t in w] for w in words] == [[1, 2, 4], [3], [5, 6]]
    times = p.token_times(tokens)
    # Punctuation starts and ends where the previous token ends (frame 4 + 1).
    assert times[2] == pytest.approx((5 * 0.08, 5 * 0.08))
    assert times[5] == pytest.approx(((12 + 4) * 0.08, (12 + 4) * 0.08))
    assert times[3] == pytest.approx((10 * 0.08, 12 * 0.08))
