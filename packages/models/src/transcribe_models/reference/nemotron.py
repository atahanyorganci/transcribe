"""NVIDIA's cache-aware streaming FastConformer RNN-T checkpoints: Nemotron 3.5 ASR
(`nvidia/nemotron-3.5-asr-streaming-0.6b`) and Parakeet realtime EOU
(`nvidia/parakeet_realtime_eou_120m-v1`). The checkpoints (`.nemo`, cached in
`~/.cache/transcribe/nemotron`), NeMo as the reference implementation (`MODELS-0002`), and
what packages record from them: the vocabulary, dimensions, attention contexts, language
prompts and tags, the end-of-utterance token.

Both are cache-aware FastConformers (causal subsampling and convolutions, attention limited
to a left context and chunks) with an RNN-T decoder. Nemotron adds a language prompt (one-hot
over `num_prompts` slots) concatenated to every encoder frame and fused by an MLP
(`prompt_kernel`); prompt `auto` lets it detect the language, and it emits a language tag
(`<de-DE>`, an ordinary vocabulary piece) after each sentence's terminal punctuation.
Parakeet realtime EOU (English, no punctuation) emits `<EOU>` at the end of each utterance.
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

AUTO = "auto"
TAG = re.compile(r"<([a-z]{2,3})-[A-Z]{2}>")
EOU = "<EOU>"
# What NeMo's text has that isn't text: language tags, utterance ends.
HIDDEN = re.compile(r"<[a-z]{2,3}-[A-Z]{2}>|<EOU>|<EOB>")
# The attribution notice the NVIDIA Open Model License (3.1) requires in a "Notice" file.
NVIDIA_NOTICE = "Licensed by NVIDIA Corporation under the NVIDIA Open Model License"


@dataclass(frozen=True)
class Checkpoint:
    """A checkpoint of the family and how packages use it."""

    package: str  # package name
    url: str
    license: str  # SPDX expression
    # The license's text (a file of `transcribe_models/licenses`) and the attribution its
    # terms ask for (`package.Terms`).
    license_text: str
    attribution: str
    # Right attention contexts (encoder frames of lookahead): offline, the ones the package's
    # streams use (the offline one: its window of one chunk is the package's only function,
    # REC-0032), and a stream's default.
    offline: int
    streams: tuple[int, ...]
    stream_default: int
    # ISO 639-1 codes ready for transcription.
    languages: tuple[str, ...]
    # The encoder's default compression (`package.COMPRESSION`).
    compression: str = "pal6"


CHECKPOINTS = {
    # Offline: the largest lookahead the model was trained with (1.12 s chunks), at least as
    # accurate as the smaller ones on LibriSpeech-20 and FLEURS de/fr (REC-0019). Streams use
    # the same one (trained also: 80, 320 and 560 ms): one window function for files and
    # streams, one copy of the weights on the Neural Engine (REC-0032).
    # Languages: the model card's "transcription-ready" and "broad-coverage" tiers.
    "3.5-asr-0.6b": Checkpoint(
        package="nemotron-3.5-asr-0.6b",
        url="https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b/resolve/main/"
        "nemotron-3.5-asr-streaming-0.6b.nemo",
        license="LicenseRef-OpenMDW-1.1",  # SPDX lists OpenMDW-1.0 only (license list 3.29)
        license_text="OpenMDW-1.1.txt",
        attribution="NVIDIA Nemotron 3.5 ASR Streaming 0.6B "
        "(https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) by NVIDIA, licensed under the OpenMDW "
        "License Agreement, version 1.1.",
        offline=13,
        streams=(13,),
        stream_default=13,
        languages=tuple(
            sorted("en es fr it pt nl de tr ru ar hi ja ko vi uk pl sv cs nb da bg fi hr sk zh hu ro et".split())
        ),
    ),
    # Trained with one context, [70, 1]: 160 ms chunks. 6-bit palettes cost it its
    # end-of-utterance detection, int8 keeps it (lesson MODELS-L-0008).
    "realtime-eou-120m": Checkpoint(
        package="parakeet-realtime-eou-120m",
        url="https://huggingface.co/nvidia/parakeet_realtime_eou_120m-v1/resolve/main/"
        "parakeet_realtime_eou_120m-v1.nemo",
        license="LicenseRef-NVIDIA-Open-Model-License",
        license_text="NVIDIA-Open-Model-License.txt",
        attribution=f"{NVIDIA_NOTICE}\n\nNVIDIA Parakeet Realtime EOU 120M v1 "
        "(https://huggingface.co/nvidia/parakeet_realtime_eou_120m-v1).",
        offline=1,
        streams=(1,),
        stream_default=1,
        languages=("en",),
        compression="int8",
    ),
}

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
    num_prompts: int  # 0 without a language prompt
    prompt_hidden: int


def name_of(stem: str) -> str | None:
    """The `CHECKPOINTS` key of the checkpoint file stem `stem` (a package's `source`), if any."""
    return next((k for k, c in CHECKPOINTS.items() if Path(c.url).stem == stem), None)


def checkpoint_path(name: str) -> Path:
    """The `.nemo` file of checkpoint `name`, downloaded to the cache on first use."""
    url = CHECKPOINTS[name].url
    path = CACHE / Path(url).name
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        print(f"  downloading {url}")
        with tempfile.NamedTemporaryFile(dir=CACHE, delete=False) as tmp:
            with urllib.request.urlopen(url) as response:
                shutil.copyfileobj(response, tmp)
        Path(tmp.name).rename(path)
    return path


def left_context(nemo) -> int:
    """Encoder frames of left attention context (the same for every trained lookahead)."""
    contexts = nemo.cfg.encoder.att_context_size
    first = contexts[0]
    return int(first[0] if hasattr(first, "__len__") else first)


def load(name: str, right: int | None = None):
    """The NeMo model (float32, CPU, eval mode, no dither) with the right context `right`
    (default: the checkpoint's offline one): the reference implementation."""
    import nemo.utils
    from nemo.collections.asr.models import ASRModel

    nemo.utils.logging.setLevel(logging.ERROR)
    model = ASRModel.restore_from(str(checkpoint_path(name)), map_location="cpu").eval()
    model.preprocessor.featurizer.dither = 0.0
    set_context(model, CHECKPOINTS[name].offline if right is None else right)
    return model


def set_context(nemo, right: int) -> None:
    """Sets the encoder's attention context to `[left, right]`."""
    nemo.encoder.set_default_att_context_size([left_context(nemo), right])


def has_prompt(nemo) -> bool:
    return hasattr(nemo, "prompt_kernel")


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
        num_prompts=int(c.model_defaults.num_prompts) if has_prompt(nemo) else 0,
        prompt_hidden=int(nemo.prompt_kernel[0].out_features) if has_prompt(nemo) else 0,
    )


def prompts(nemo) -> dict[str, int]:
    """Language (bare code, locale or `auto`) -> prompt slot: NeMo's prompt dictionary, plus
    the bare codes it lacks (`ja`, `zh`, `vi`, …) for their first locale in its order. Empty
    without a prompt."""
    if not has_prompt(nemo):
        return {}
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


def eou_token(vocab: list[str]) -> int | None:
    """The end-of-utterance token, if the model has one."""
    return vocab.index(EOU) if EOU in vocab else None


def nemo_hypothesis(nemo, audio: np.ndarray, language: str = AUTO):
    """NeMo's offline transcription of `audio` (batch 1, greedy, the encoder's current
    attention context): text (with language tags or `<EOU>`), tokens and frames."""
    prompt = {"target_lang": nemo_language(nemo, language)} if has_prompt(nemo) else {}
    hyp = nemo.transcribe([audio], batch_size=1, return_hypotheses=True, timestamps=True, verbose=False, **prompt)[0]
    # `transcribe` leaves the encoder's modules in training mode (dropout on) while the model
    # reports eval mode; later `forward` calls would be random (lesson MODELS-L-0005).
    nemo.eval()
    return hyp.text, hyp.y_sequence.tolist(), [int(t) for t in hyp.timestamp["timestep"]]
