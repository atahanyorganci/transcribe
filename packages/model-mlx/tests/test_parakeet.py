"""Parakeet: the on-device greedy TDT steps against a literal translation of NeMo's label
looping (batch 1) on random tiny models, and the host-side rules of the Python decoder
(vocabulary, chunks, words, token times)."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from transcribe_model_mlx.decode.parakeet import Parakeet, Token, Vocab, quietest
from transcribe_model_mlx.models import parakeet as pm

DIMS = pm.Dims(
    n_mels=8,
    d_model=8,
    n_layers=1,
    n_heads=2,
    ff_dim=16,
    conv_kernel=3,
    subsampling_channels=4,
    pred_hidden=6,
    pred_layers=2,
    joint_hidden=5,
    vocab_size=6,
    num_durations=3,
)


def tiny_model(seed: int, max_symbols: int) -> pm.Model:
    rng = np.random.default_rng(seed)
    h, j, v = DIMS.pred_hidden, DIMS.joint_hidden, DIMS.vocab_size
    w = {"decoder.prediction.embed.weight": rng.standard_normal((v + 1, h)).astype(np.float32)}
    w["decoder.prediction.embed.weight"][v] = 0  # blank embeds to zeros
    for layer in range(DIMS.pred_layers):
        w[f"lstm.{layer}.weight"] = rng.standard_normal((4 * h, 2 * h)).astype(np.float32)
        w[f"lstm.{layer}.bias"] = rng.standard_normal(4 * h).astype(np.float32)
    w["joint.pred.weight"] = rng.standard_normal((j, h)).astype(np.float32)
    w["joint.pred.bias"] = rng.standard_normal(j).astype(np.float32)
    w["joint.joint_net.2.weight"] = rng.standard_normal((v + 1 + DIMS.num_durations, j)).astype(np.float32) * 2
    w["joint.joint_net.2.bias"] = rng.standard_normal(v + 1 + DIMS.num_durations).astype(np.float32)
    weights = {k: mx.array(a) for k, a in w.items()}
    return pm.Model(DIMS, weights, durations=(0, 1, 2), max_symbols=max_symbols)


def nemo_label_looping(m: pm.Model, enc: np.ndarray, length: int) -> list[tuple[int, int, int]]:
    """NeMo `tdt_label_looping.torch_impl` for batch 1, statement for statement (without
    fusion models): `(token, frame, duration)` of every emitted token."""
    p, blank, durations = m.weights, m.blank, m.durations
    hyps = []
    last_nb_timestamp, last_nb_timestamp_lasts = -1, 0
    last_timestamp = max(length - 1, 0)
    t = 0
    safe_t = min(t, last_timestamp)
    active = t < length
    h = mx.zeros((DIMS.pred_layers, 1, DIMS.pred_hidden))
    c = mx.zeros_like(h)
    g, h, c = pm.predict(m, p, mx.array([blank]), h, c)

    def joint(frame):
        z = mx.maximum(mx.array(enc[frame : frame + 1]) + g, 0)
        logits = np.array(pm._linear(m, p, "joint.joint_net.2", z)[0])
        return int(logits[: blank + 1].argmax()), durations[int(logits[blank + 1 :].argmax())]

    while active:
        active_prev = active
        label, duration = joint(safe_t)
        if label == blank and duration == 0:
            duration = 1
        t_label = t
        t += duration
        safe_t = min(t, last_timestamp)
        active = t < length
        advance = active and label == blank
        while advance:
            t_label = t
            label, duration = joint(safe_t)
            if label == blank and duration == 0:
                duration = 1
            t += duration
            safe_t = min(t, last_timestamp)
            active = t < length
            advance = active and label == blank
        found = active_prev and label != blank
        if found:
            hyps.append((label, t_label, duration))
            last_nb_timestamp_lasts = last_nb_timestamp_lasts + 1 if last_nb_timestamp == t_label else 1
            last_nb_timestamp = t_label
            g, h, c = pm.predict(m, p, mx.array([label]), h, c)
        force = active and label != blank and last_nb_timestamp_lasts >= m.max_symbols and last_nb_timestamp == t
        if force:
            t += 1
            safe_t = min(t, last_timestamp)
            active = t < length
    return hyps


def device_steps(m: pm.Model, enc: np.ndarray, length: int, steps: int) -> list[tuple[int, int, int]]:
    """The exported decoder's loop, as `decode.parakeet.Parakeet.decode` runs it."""
    state = list(pm.initial_state(m))
    enc_a, length_a = mx.array(enc), mx.array([length], dtype=mx.int32)
    out = []
    for _ in range(1000):
        tokens, frames, durations, *state = pm.decode_steps(m, m.weights, steps, enc_a, length_a, *state)
        for tok, fr, du in zip(
            np.array(tokens).tolist(), np.array(frames).tolist(), np.array(durations).tolist(), strict=True
        ):
            if tok >= 0:
                out.append((tok, fr, du))
        if int(state[0].item()) >= length:
            return out
    raise AssertionError("did not finish")


@pytest.mark.parametrize("max_symbols", [1, 2, 10])
def test_device_steps_equal_nemo_label_looping(max_symbols: int) -> None:
    emitted = zero_duration = 0
    for seed in range(40):
        m = tiny_model(seed, max_symbols)
        rng = np.random.default_rng(1000 + seed)
        frames = int(rng.integers(1, 25))
        length = int(rng.integers(1, frames + 1))  # padded encoder output
        enc = (rng.standard_normal((frames, DIMS.joint_hidden)) * 2).astype(np.float32)
        expected = nemo_label_looping(m, enc, length)
        for steps in (1, 3, 8):
            assert device_steps(m, enc, length, steps) == expected, (seed, steps)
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
