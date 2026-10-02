"""Cache-aware RNN-T models (Nemotron, Parakeet realtime EOU): the host's greedy RNN-T loop
(`decode.nemotron.Greedy`) against NeMo's label looping (batch 1) on random tiny models, the
window plans (offline and streamed) against NeMo's encoded length, streams against offline
decoding, and the host-side rules (prompts, language tags, utterance ends, segments)."""

from __future__ import annotations

import numpy as np
import pytest

from test_parakeet import BLANK, LAYERS, H, TinyModel, nemo_label_looping
from transcribe_models.decode.nemotron import Nemotron, Planner, Window, subsampled, windows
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
    "attention_context": [56, 13],
    "streams": [0, 3, 6, 13],
    "stream_default": 3,
    "blank": BLANK,
    "max_symbols": 10,
    "decoder_frames": 4,
    "dims": {"num_prompts": 8},
    "prompts": {"en": 0, "en-US": 0, "de": 3, "de-DE": 3, "auto": 7},
    "language_tags": {"4": "en", "5": "de"},
    "languages": ["de", "en"],
    "eou": None,
    "eob": None,
}
# Parakeet realtime EOU: no prompt, `<EOU>` and `<EOB>`, English only.
EOU_CONFIG = dict(
    CONFIG,
    attention_context=[70, 1],
    streams=[1],
    stream_default=1,
    prompts={},
    language_tags={},
    languages=["en"],
    eou=4,
    eob=5,
)
EOU_PIECES = ["<unk>", "▁a", "b", ".", "<EOU>", "<EOB>"]


class RnntModel(TinyModel):
    """`TinyModel` as an RNN-T: the joint has no duration head, so NeMo's TDT label looping
    with the single duration 0 is its RNN-T label looping (a blank advances one frame)."""

    def joint_decision(self, frame, g):
        token, _ = super().joint_decision(frame, g)
        return token, 0


class TinyNemotron(Nemotron):
    """A tiny decoder; its encoder's frames depend on the global frame index only (as the
    cache-aware encoder's do), whatever the windows."""

    def __init__(
        self,
        model: TinyModel | None = None,
        max_symbols: int = 10,
        pieces: list[str] | None = None,
        config: dict = CONFIG,
        seed: int = 0,
    ):
        self.config = dict(config, max_symbols=max_symbols)
        self._setup(pieces or ["<unk>", "▁a", "b", ".", "<en-US>", "<de-DE>"])
        self.model = model
        self.enc = np.random.default_rng(seed).standard_normal((2000, 5)) * 2
        self.encoded: list[Window] = []

    def encode_window(self, window, audio, prompt):
        self.encoded.append(window)
        return self.enc[window.frame : window.frame + window.valid]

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
        plan = windows(samples, sizes, CONFIG, 14)
        assert sum(w.valid for w in plan) == subsampled(samples // 160), samples
        first = plan[0]
        assert first.start == -16 and first.lead == 16 and first.frame == 0
        position, frame = 8 * first.size - 7, first.valid
        for w in plan[1:]:
            assert w.lead == 0 and w.start == position - 9 and w.frame == frame and w.chunk == 14
            position += 8 * w.size
            frame += w.valid
        assert all(w.valid == w.size for w in plan[:-1])
        # The last window is the smallest that holds the rest.
        assert plan[-1].size == next((s for s in sizes if s >= plan[-1].valid), sizes[-1])
    assert windows(159, sizes, CONFIG, 14) == []


@pytest.mark.parametrize("chunk", [1, 2, 4, 7, 14])
def test_stream_windows_add_up_to_nemos_encoded_length(chunk: int) -> None:
    rng = np.random.default_rng(chunk)
    for samples in [0, 100, 160, 1279, 1280, 2000, 16_000, 17_600, 176_000] + list(rng.integers(0, 200_000, 100)):
        planner, plan, received = Planner(CONFIG, [chunk], chunk), [], 0
        while received < samples:
            received = min(samples, received + int(rng.integers(1, 5000)))
            ready = planner.ready(received)
            # A window is encoded once the last STFT window of its slice has arrived, whole.
            assert all(w.sample_end() <= received and w.valid == w.size for w in ready)
            plan += ready
        plan += planner.finish(samples)
        mel = samples // 160
        assert sum(w.valid for w in plan) == (subsampled(mel) if mel else 0), samples
        frame = 0
        for w in plan:
            # Slices start at a multiple of 8 mel frames; frames before the audio are lead.
            assert w.valid > 0 and w.frame == frame and w.start % 8 == 0 and w.lead == max(0, -w.start)
            assert w.cached == min(56, w.frame)
            frame += w.valid


def test_window_audio_slices() -> None:
    w = windows(16_000, CONFIG["windows"], CONFIG, 14)[0]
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
    assert Window(98, 14, 0, 0, -16, 16, 100, 10, 160, 512, 793) == Window(
        98, 14, 0, 0, -16, 16, 100, 10, 160, 512, 793
    )


def test_stream_context_is_the_closest_chunk() -> None:
    m = TinyNemotron()
    assert m.stream_context(None) == 3
    assert [m.stream_context(s) for s in (0.0, 0.08, 0.2, 0.33, 0.5, 0.9, 5.0)] == [0, 0, 0, 3, 6, 13, 13]
    assert TinyNemotron(config=EOU_CONFIG, pieces=EOU_PIECES).stream_context(1.0) == 1


@pytest.mark.parametrize("config", [CONFIG, EOU_CONFIG], ids=["nemotron", "eou"])
def test_streams_decode_the_offline_tokens_and_commit_once(config: dict) -> None:
    pieces = EOU_PIECES if config["eou"] is not None else None
    commits = eous = restarts = 0
    for seed in range(30):
        rng = np.random.default_rng(seed)
        audio = np.zeros(int(rng.integers(0, 64_000)), np.float32)
        offline = TinyNemotron(RnntModel(seed), pieces=pieces, config=config, seed=seed)
        expected = offline.transcribe(audio, timestamps=True)
        # An utterance end restarts the encoder's caches at the next chunk (offline: in a
        # window that holds the rest of the audio).
        restarts += sum(1 for w in offline.encoded if w.frame > 0 and w.cached == 0)
        for latency in (0.08, 0.32, 1.12):
            m = TinyNemotron(RnntModel(seed), pieces=pieces, config=config, seed=seed)
            stream = m.stream(None, latency)
            committed = []
            start = 0
            while start < len(audio):
                n = int(rng.integers(1, 6000))
                update = stream.push(audio[start : start + n])
                start += n
                committed += update.committed
                commits += len(update.committed)
                eous += update.end_of_utterance
                # The tentative segments follow the committed ones (from the frame of their
                # last token: a frame can emit several tokens).
                assert all(s.start >= c.end - 0.08 - 1e-9 for s in update.tentative for c in committed[-1:])
            transcript = stream.finish()
            assert [(t.id, t.frame) for t in stream.all] == [(t.id, t.frame) for t in offline.stats.tokens]
            assert transcript.segments[: len(committed)] == committed  # never revised
            assert transcript == expected
            chunk = m.stream_context(latency) + 1
            assert {w.size for w in m.encoded} <= {chunk}
    assert commits > 20 and (eous > 5 and restarts > 5 or config is CONFIG and restarts == 0)


def test_utterance_ends_close_segments_and_are_not_text() -> None:
    m = TinyNemotron(config=EOU_CONFIG, pieces=EOU_PIECES)
    # "a b <EOU> a . <EOB> b ." : an utterance, a backchannel, an open sentence.
    ids = [1, 2, 4, 1, 3, 5, 2, 3]
    tokens = [Token(t, k, 1) for k, t in enumerate(ids)]
    segments, consumed, eou = m.segments(tokens, ended=False)
    assert [(s.text, s.tokens, s.start, s.end) for s in segments] == [
        ("ab", [1, 2], 0.0, 0.16),
        ("a.", [1, 3], 0.24, 0.4),
    ]
    assert consumed == 6 and eou
    # The last sentence end is undecided until the next token or the end of the audio.
    assert m.segments(tokens[6:], ended=False) == ([], 0, False)
    assert [s.text for s in m.segments(tokens[6:], ended=True)[0]] == ["b."]
    m.tokens = lambda audio, language=None: tokens
    transcript = m.transcribe(np.zeros(16_000, np.float32))
    assert transcript.text == "ab a.b." and transcript.language == "en"  # "b" doesn't start a word
    assert transcript.segments[0].tokens == [1, 2, 1, 3, 2, 3]
    with pytest.raises(ValueError):
        m.prompt("de")
    assert m.prompt("en") is None and m.prompt(None) is None
