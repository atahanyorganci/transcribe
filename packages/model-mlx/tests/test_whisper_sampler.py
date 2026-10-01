"""`models.whisper.sample` against openai-whisper's logit filters (`SuppressTokens`,
`SuppressBlank`, `ApplyTimestampRules`) and `GreedyDecoder`, on random logits over a small
vocabulary laid out like Whisper's: text, EOT and special tokens, then timestamps."""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

torch = pytest.importorskip("torch")
decoding = pytest.importorskip("whisper.decoding")

from transcribe_model_mlx.models import whisper as wm  # noqa: E402

V, EOT, NO_TIMESTAMPS, TB = 160, 40, 45, 60  # timestamps are 60..159 (0.00 … 1.98 s)
SUPPRESS = [41, 42, 43, 44, 46]  # special tokens other than EOT and <|notimestamps|>
BLANK = [7]  # " "
MAX_INITIAL = 10
TOKENS = wm.SamplerTokens(eot=EOT, no_timestamps=NO_TIMESTAMPS, timestamp_begin=TB, max_initial_timestamp=MAX_INITIAL)


def reference_step(logits: np.ndarray, sampled: list[int], timestamps: bool) -> tuple[int, float]:
    """openai-whisper's filters and greedy update for one step (`sample_begin` = 0)."""
    tokenizer = SimpleNamespace(eot=EOT, no_timestamps=NO_TIMESTAMPS, timestamp_begin=TB)
    tokens = torch.tensor([sampled], dtype=torch.long).reshape(1, len(sampled))
    x = torch.from_numpy(logits.copy())[None]
    if not sampled:
        x[:, BLANK + [EOT]] = -np.inf  # SuppressBlank
    decoding.SuppressTokens(SUPPRESS).apply(x, tokens)
    if timestamps:
        decoding.ApplyTimestampRules(tokenizer, 0, MAX_INITIAL).apply(x, tokens)
    token = int(x.argmax(dim=-1))
    logprob = float(torch.log_softmax(x.float(), dim=-1)[0, token])
    return token, logprob


def bias(first: bool) -> mx.array:
    b = np.zeros(V, np.float32)
    b[SUPPRESS] = -np.inf
    if first:
        b[BLANK + [EOT]] = -np.inf
    return mx.array(b)


@pytest.mark.parametrize("timestamps", [True, False])
def test_sampler_matches_openai(timestamps: bool) -> None:
    rng = np.random.default_rng(0)
    steps = 0
    for _ in range(300):
        sampled: list[int] = []
        state = [mx.array([v], dtype=mx.int32) for v in (0, -1, -1, -1)]
        for _ in range(12):
            # Peaked random logits so every rule (pairs, forcing, monotonicity) gets exercised.
            logits = (rng.standard_normal(V) * rng.uniform(0.5, 6.0)).astype(np.float32)
            logits[rng.integers(0, V, 3)] += rng.uniform(0, 8)
            expected, expected_logprob = reference_step(logits, sampled, timestamps)
            token, logprob, *state = wm.sample(
                TOKENS, mx.array(logits).reshape(1, 1, V), bias(not sampled), mx.array([timestamps]), *state
            )
            assert int(token.item()) == expected, (sampled, expected, int(token.item()))
            assert float(logprob.item()) == pytest.approx(expected_logprob, abs=1e-4)
            steps += 1
            if expected == EOT:
                break
            sampled.append(expected)
            assert [int(s.item()) for s in state] == [
                len(sampled),
                sampled[-1],
                sampled[-2] if len(sampled) > 1 else -1,
                next((t for t in reversed(sampled) if t >= TB), -1),
            ]
    assert steps > 1000


def test_first_timestamp_is_bounded() -> None:
    logits = np.zeros(V, np.float32)
    logits[TB + MAX_INITIAL + 5] = 10.0  # likeliest, but past max_initial_timestamp
    logits[3] = 20.0  # text is never allowed first
    state = [mx.array([v], dtype=mx.int32) for v in (0, -1, -1, -1)]
    token, *_ = wm.sample(TOKENS, mx.array(logits).reshape(1, 1, V), bias(True), mx.array([True]), *state)
    assert TB <= int(token.item()) <= TB + MAX_INITIAL
