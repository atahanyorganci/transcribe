"""Word error rate, normalization, and a smoke test of `transcribe-eval` (skipped without the
whisper-tiny package or LibriSpeech in `testdata/`)."""

from __future__ import annotations

import pytest

from transcribe_models import paths
from transcribe_models.eval import cli, datasets, runner, wer


def test_errors_and_wer() -> None:
    e = wer.errors("the cat sat on the mat", "the cat sat on a mat today")
    assert (e.words, e.substitutions, e.deletions, e.insertions) == (6, 1, 0, 1)
    assert e.wer == pytest.approx(2 / 6)
    assert wer.errors("a b", "") == wer.Errors(2, 0, 2, 0)
    assert wer.errors("", "a") == wer.Errors(0, 0, 0, 1)
    assert wer.total([wer.errors("a b", "a b"), wer.errors("c d", "c")]).wer == pytest.approx(1 / 4)


def test_english_normalizer() -> None:
    normalize = wer.normalizer("en")
    assert normalize("Mr. Smith's colour, isn't it?") == normalize("mister smith's color is not it")
    assert wer.errors(normalize("Twenty-one dollars."), normalize("$21")).errors == 0


def test_bootstrap_delta() -> None:
    a = [wer.Errors(10, 1, 0, 0)] * 50
    b = [wer.Errors(10, 0, 0, 0)] * 50
    delta, low, high = wer.bootstrap_delta(a, b)
    assert delta == pytest.approx(0.1) and low == pytest.approx(0.1) and high == pytest.approx(0.1)
    assert wer.bootstrap_delta(b, b) == (0.0, 0.0, 0.0)
    assert wer.bootstrap_delta(a, b, seed=1) == wer.bootstrap_delta(a, b, seed=1)


def test_sample_is_seeded_and_sorted() -> None:
    utterances = [datasets.Utterance(f"u-{i:03d}", "", datasets.testdata()) for i in range(50)]
    picked = datasets.sample(utterances, 10)
    assert picked == datasets.sample(utterances, 10)
    assert [u.id for u in picked] == sorted(u.id for u in picked)


TINY = paths.models_dir() / "whisper-tiny.en-coreml"
LIBRISPEECH = datasets.testdata() / "librispeech" / "LibriSpeech" / "test-clean"


@pytest.mark.skipif(not (TINY.is_dir() and LIBRISPEECH.is_dir()), reason="needs whisper-tiny.en and LibriSpeech")
def test_eval_smoke(tmp_path, capsys) -> None:
    utterances = datasets.librispeech()[:3]
    run = runner.run_package(TINY, utterances)
    assert len(run.results) == 3 and run.errors.words > 0
    assert run.errors.wer < 0.2
    assert runner.checkpoint_of(TINY) == "tiny.en"
    cli.main([str(TINY), "--limit", "2", "--reports", str(tmp_path)])
    assert "whisper-tiny.en-coreml" in capsys.readouterr().out
    assert (tmp_path / "librispeech-20" / "whisper-tiny.en-coreml.json").exists()
