"""NVIDIA Parakeet TDT: checkpoints (`.nemo`, cached in `~/.cache/transcribe/parakeet`),
NeMo as the reference implementation (`MODELS-0002`), and the vocabulary and dimensions
packages record."""

from __future__ import annotations

import logging
import re
import shutil
import tarfile
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CHECKPOINTS = {
    "tdt-0.6b-v2": "https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2/resolve/main/parakeet-tdt-0.6b-v2.nemo",
    "tdt-0.6b-v3": "https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3/resolve/main/parakeet-tdt-0.6b-v3.nemo",
}
# The attribution the CC BY 4.0 license asks for (README: "NVIDIA Parakeet TDT 0.6B v2/v3").
TITLES = {"tdt-0.6b-v2": "NVIDIA Parakeet TDT 0.6B v2", "tdt-0.6b-v3": "NVIDIA Parakeet TDT 0.6B v3"}
# Languages from the model cards: v2 is English; v3 covers 25 European languages.
LANGUAGES = {
    "tdt-0.6b-v2": ["en"],
    "tdt-0.6b-v3": sorted("bg hr cs da nl en et fi fr de el hu it lv lt mt pl pt ro sk sl es sv ru uk".split()),
}


CACHE = Path.home() / ".cache" / "transcribe" / "parakeet"


@dataclass(frozen=True)
class Dims:
    """Dimensions of a Parakeet TDT checkpoint."""

    n_mels: int
    d_model: int
    n_layers: int
    n_heads: int
    ff_dim: int
    conv_kernel: int
    subsampling_channels: int
    pred_hidden: int
    pred_layers: int
    joint_hidden: int
    vocab_size: int  # without blank; blank is `vocab_size`
    num_durations: int


def checkpoint_path(name: str) -> Path:
    """The `.nemo` file of checkpoint `name`, downloaded to the cache on first use."""
    path = CACHE / f"parakeet-{name}.nemo"
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        print(f"  downloading {CHECKPOINTS[name]}")
        with tempfile.NamedTemporaryFile(dir=CACHE, delete=False) as tmp:
            with urllib.request.urlopen(CHECKPOINTS[name]) as response:
                shutil.copyfileobj(response, tmp)
        Path(tmp.name).rename(path)
    return path


def load(name: str):
    """The NeMo model (float32, CPU, eval mode): the reference implementation."""
    import nemo.utils
    from nemo.collections.asr.models import ASRModel

    nemo.utils.logging.setLevel(logging.ERROR)
    return ASRModel.restore_from(str(checkpoint_path(name)), map_location="cpu").eval()


def vocabulary_file(name: str, out: Path) -> Path:
    """Writes the SentencePiece pieces in id order (from the checkpoint's
    `tokenizer.vocab`, `<piece>\\t<score>` lines) to `out`."""
    with tarfile.open(checkpoint_path(name)) as tar:
        member = next(m for m in tar.getmembers() if m.name.endswith("_tokenizer.vocab"))
        lines = tar.extractfile(member).read().decode("utf-8").splitlines()
    pieces = [line.split("\t")[0] for line in lines if line]
    out.write_text("".join(f"{piece}\n" for piece in pieces))
    return out


def dims_of(nemo) -> Dims:
    c = nemo.cfg
    return Dims(
        n_mels=c.preprocessor.features,
        d_model=c.encoder.d_model,
        n_layers=c.encoder.n_layers,
        n_heads=c.encoder.n_heads,
        ff_dim=c.encoder.d_model * c.encoder.ff_expansion_factor,
        conv_kernel=c.encoder.conv_kernel_size,
        subsampling_channels=c.encoder.subsampling_conv_channels,
        pred_hidden=c.decoder.prednet.pred_hidden,
        pred_layers=c.decoder.prednet.pred_rnn_layers,
        joint_hidden=c.joint.jointnet.joint_hidden,
        vocab_size=c.decoder.vocab_size,
        num_durations=len(c.decoding.durations),
    )


def punctuation(pieces: list[str]) -> list[str]:
    """Punctuation characters of the vocabulary, as NeMo's `extract_punctuation_from_vocab`:
    Unicode category P* in pieces that aren't special (`<…>`, `[…]`, `##…`, `▁…`, blank)."""
    import unicodedata

    special = re.compile(r"^\[.*\]$|^<.*>$|^##|^\u2581|^\s*$")
    return sorted(
        {ch for piece in pieces if not special.match(piece) for ch in piece if unicodedata.category(ch).startswith("P")}
    )


def nemo_hypothesis(nemo, audio: np.ndarray):
    """NeMo's transcription of `audio` (batch 1, greedy, its default decoding): text,
    tokens, frames and durations."""
    hyp = nemo.transcribe([audio], batch_size=1, return_hypotheses=True, timestamps=True, verbose=False)[0]
    nemo.eval()  # `transcribe` leaves the encoder in training mode (lesson MODELS-L-0005)
    return hyp.text, hyp.y_sequence.tolist(), list(hyp.timestamp["timestep"]), list(hyp.token_duration)
