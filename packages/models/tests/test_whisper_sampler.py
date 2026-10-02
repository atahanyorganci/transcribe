"""`decode.whisper.sample`, the host sampler, against openai-whisper's logit filters (`SuppressTokens`,
`SuppressBlank`, `ApplyTimestampRules`) and `GreedyDecoder`, on random logits over a small
vocabulary laid out like Whisper's: text, EOT and special tokens, then timestamps."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
decoding = pytest.importorskip("whisper.decoding")

from transcribe_models.decode.whisper import SamplerState, sample  # noqa: E402

V, EOT, NO_TIMESTAMPS, TB = 160, 40, 45, 60  # timestamps are 60..159 (0.00 … 1.98 s)
SUPPRESS = [41, 42, 43, 44, 46]  # special tokens other than EOT and <|notimestamps|>
BLANK = [7]  # " "
MAX_INITIAL = 10
TOKENS = {"eot": EOT, "no_timestamps": NO_TIMESTAMPS, "timestamp_begin": TB}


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


def bias(first: bool) -> np.ndarray:
    b = np.zeros(V)
    b[SUPPRESS] = -np.inf
    if first:
        b[BLANK + [EOT]] = -np.inf
    return b


@pytest.mark.parametrize("timestamps", [True, False])
def test_sampler_matches_openai(timestamps: bool) -> None:
    rng = np.random.default_rng(0)
    steps = 0
    for _ in range(300):
        sampled: list[int] = []
        state = SamplerState()
        for _ in range(12):
            # Peaked random logits so every rule (pairs, forcing, monotonicity) gets exercised.
            logits = (rng.standard_normal(V) * rng.uniform(0.5, 6.0)).astype(np.float32)
            logits[rng.integers(0, V, 3)] += rng.uniform(0, 8)
            expected, expected_logprob = reference_step(logits, sampled, timestamps)
            token, logprob = sample(TOKENS, logits, bias(not sampled), timestamps, state, MAX_INITIAL)
            assert token == expected, (sampled, expected, token)
            assert logprob == pytest.approx(expected_logprob, abs=1e-4)
            steps += 1
            if expected == EOT:
                break
            sampled.append(expected)
            state = state.after(token, TB)
            assert (state.n, state.last, state.penultimate, state.last_timestamp) == (
                len(sampled),
                sampled[-1],
                sampled[-2] if len(sampled) > 1 else -1,
                next((t for t in reversed(sampled) if t >= TB), -1),
            )
    assert steps > 1000


def test_first_timestamp_is_bounded() -> None:
    logits = np.zeros(V, np.float32)
    logits[TB + MAX_INITIAL + 5] = 10.0  # likeliest, but past max_initial_timestamp
    logits[3] = 20.0  # text is never allowed first
    token, _ = sample(TOKENS, logits, bias(True), True, SamplerState(), MAX_INITIAL)
    assert TB <= token <= TB + MAX_INITIAL
