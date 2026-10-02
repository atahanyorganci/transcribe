"""NVIDIA Nemotron 3.5 ASR (`nvidia/nemotron-3.5-asr-streaming-0.6b`): the checkpoint (`.nemo`,
cached in `~/.cache/transcribe/nemotron`), NeMo as the reference implementation
(`MODELS-0002`), offline with the 1.12 s lookahead, and what packages record from it: the
vocabulary, dimensions, language prompts and tags.

The model is a cache-aware FastConformer with an RNN-T decoder. A language prompt (one-hot
over `num_prompts` slots) is concatenated to every encoder frame and fused by an MLP
(`prompt_kernel`); prompt `auto` lets the model detect the language. The model emits a
language tag (`<de-DE>`, an ordinary vocabulary piece) after each sentence's terminal
punctuation, with a given language too.
"""

from __future__ import annotations

import logging
import re
import shutil
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CHECKPOINTS = {
    "3.5-asr-0.6b": "https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b/resolve/main/"
    "nemotron-3.5-asr-streaming-0.6b.nemo",
}
LICENSE = "LicenseRef-OpenMDW-1.1"  # SPDX lists OpenMDW-1.0 only (license list 3.29)
LICENSE_URL = "https://openmdw.ai/license/1-1/"
# Offline decoding uses the largest lookahead the model was trained with: [left, right]
# encoder frames of attention context (56 frames = 4.48 s left; 13 right: chunks of 1.12 s).
# On LibriSpeech-20 and FLEURS de/fr it is at least as accurate as the smaller ones.
ATT_CONTEXT = (56, 13)
# Languages ready for transcription out of the box (the model card's "transcription-ready"
# and "broad-coverage" tiers), as the prompt dictionary's bare codes.
LANGUAGES = sorted("en es fr it pt nl de tr ru ar hi ja ko vi uk pl sv cs nb da bg fi hr sk zh hu ro et".split())
AUTO = "auto"
TAG = re.compile(r"<([a-z]{2,3})-[A-Z]{2}>")

CACHE = Path.home() / ".cache" / "transcribe" / "nemotron"


@dataclass(frozen=True)
class Dims:
    """Dimensions of a Nemotron 3.5 ASR checkpoint."""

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
    num_prompts: int
    prompt_hidden: int


def checkpoint_path(name: str) -> Path:
    """The `.nemo` file of checkpoint `name`, downloaded to the cache on first use."""
    path = CACHE / f"nemotron-{name.replace('-asr-', '-asr-streaming-')}.nemo"
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        print(f"  downloading {CHECKPOINTS[name]}")
        with tempfile.NamedTemporaryFile(dir=CACHE, delete=False) as tmp:
            with urllib.request.urlopen(CHECKPOINTS[name]) as response:
                shutil.copyfileobj(response, tmp)
        Path(tmp.name).rename(path)
    return path


def load(name: str):
    """The NeMo model (float32, CPU, eval mode, no dither) with the offline lookahead: the
    reference implementation."""
    import nemo.utils
    from nemo.collections.asr.models import ASRModel

    nemo.utils.logging.setLevel(logging.ERROR)
    model = ASRModel.restore_from(str(checkpoint_path(name)), map_location="cpu").eval()
    model.preprocessor.featurizer.dither = 0.0
    model.encoder.set_default_att_context_size(list(ATT_CONTEXT))
    return model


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
        num_prompts=int(c.model_defaults.num_prompts),
        prompt_hidden=int(nemo.prompt_kernel[0].out_features),
    )


def prompts(nemo) -> dict[str, int]:
    """Language (bare code, locale or `auto`) -> prompt slot: NeMo's prompt dictionary, plus
    the bare codes it lacks (`ja`, `zh`, `vi`, …) for their first locale in its order."""
    out = {str(k): int(v) for k, v in nemo.cfg.model_defaults.prompt_dictionary.items()}
    for key, slot in list(out.items()):
        code = key.split("-")[0]
        out.setdefault(code, slot)
    return out


def nemo_language(nemo, language: str | None) -> str:
    """A key of NeMo's prompt dictionary for `language` (`None`: `auto`): the language
    itself, or the locale whose slot `prompts` gives it."""
    keys = nemo.cfg.model_defaults.prompt_dictionary
    language = language or AUTO
    if language in keys:
        return language
    slot = prompts(nemo)[language]
    return next(str(k) for k, v in keys.items() if int(v) == slot)


def pieces(nemo) -> list[str]:
    """SentencePiece pieces in id order (blank, id `vocab_size`, has none)."""
    tokenizer = nemo.tokenizer.tokenizer
    return [tokenizer.id_to_piece(i) for i in range(tokenizer.get_piece_size())]


def vocabulary_file(nemo, out: Path) -> Path:
    """Writes the pieces in id order, one per line (`vocab.sentencepiece`)."""
    out.write_text("".join(f"{piece}\n" for piece in pieces(nemo)), encoding="utf-8")
    return out


def language_tags(vocab: list[str]) -> dict[str, str]:
    """Token id -> language code (`<de-DE>` -> `de`) of the language tags the model emits."""
    return {str(i): m.group(1) for i, piece in enumerate(vocab) if (m := TAG.fullmatch(piece))}


def license_text() -> str:
    """The OpenMDW-1.1 license text, which must ship with the weights (copied from
    LICENSE_URL into `transcribe_models/licenses`)."""
    return (Path(__file__).parent.parent / "licenses" / "OpenMDW-1.1.txt").read_text(encoding="utf-8")


def nemo_hypothesis(nemo, audio: np.ndarray, language: str = AUTO):
    """NeMo's offline transcription of `audio` (batch 1, greedy): text (with language tags),
    tokens and frames."""
    hyp = nemo.transcribe(
        [audio],
        batch_size=1,
        return_hypotheses=True,
        timestamps=True,
        verbose=False,
        target_lang=nemo_language(nemo, language),
    )[0]
    # `transcribe` leaves the encoder's modules in training mode (dropout on) while the model
    # reports eval mode; later `forward` calls would be random (lesson MODELS-L-0005).
    nemo.eval()
    return hyp.text, hyp.y_sequence.tolist(), [int(t) for t in hyp.timestamp["timestep"]]
