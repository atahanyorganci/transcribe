"""Long-form splitting rules of the Python Whisper decoder (same cases as the Rust
`whisper::segments` tests)."""

from __future__ import annotations

from transcribe_model_mlx.decode.whisper import TIME_PRECISION, split_window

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
