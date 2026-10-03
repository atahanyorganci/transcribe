"""Cohere Transcribe (`CohereLabs/cohere-transcribe-03-2026`, Apache-2.0): the checkpoint
(Hugging Face, gated with automatic approval: log in with `hf auth login` and accept the
terms), `transformers` as the reference implementation (`CohereAsrForConditionalGeneration`,
float32, dither off), and what packages record from it: the vocabulary, special tokens,
prompts and dimensions.

The model is a FastConformer encoder (48 layers of 1,280) and a Transformer decoder (8 layers
of 1,024) that writes text after a 10-token prompt naming the language twice. It has no
language detection and no timestamps.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = "CohereLabs/cohere-transcribe-03-2026"
CHECKPOINTS = {"transcribe-03-2026": REPO}
LICENSE = "Apache-2.0"
SOURCE = f"https://huggingface.co/{REPO}"
ATTRIBUTION = f"Cohere Transcribe 03-2026 ({SOURCE}) by Cohere Labs, licensed under the Apache License, Version 2.0."
# `CohereAsrProcessor.LANGUAGES`.
LANGUAGES = sorted("ar de el en es fr it ja ko nl pl pt vi zh".split())
# Languages written without spaces between words: chunk texts are joined without one.
NO_SPACE_LANGUAGES = ["ja", "zh"]
DEFAULT_LANGUAGE = "en"


@dataclass(frozen=True)
class Dims:
    """Dimensions of a Cohere Transcribe checkpoint."""

    n_mels: int
    d_model: int
    n_layers: int
    n_heads: int
    ff_dim: int
    conv_kernel: int
    subsampling_channels: int
    dec_model: int
    dec_layers: int
    dec_heads: int
    dec_ff_dim: int
    dec_positions: int
    vocab_size: int


def load():
    """`(processor, model)`: transformers' implementation in float32 on the CPU, eval mode,
    dither off: the reference."""
    import torch
    from transformers import AutoProcessor, CohereAsrForConditionalGeneration

    processor = AutoProcessor.from_pretrained(REPO)
    processor.feature_extractor.dither = 0.0
    model = CohereAsrForConditionalGeneration.from_pretrained(REPO, dtype=torch.float32).eval()
    return processor, model


def dims_of(model) -> Dims:
    c = model.config
    e = c.encoder_config
    return Dims(
        n_mels=e.num_mel_bins,
        d_model=e.hidden_size,
        n_layers=e.num_hidden_layers,
        n_heads=e.num_attention_heads,
        ff_dim=e.intermediate_size,
        conv_kernel=e.conv_kernel_size,
        subsampling_channels=e.subsampling_conv_channels,
        dec_model=c.hidden_size,
        dec_layers=c.num_hidden_layers,
        dec_heads=c.num_attention_heads,
        dec_ff_dim=c.intermediate_size,
        dec_positions=c.max_position_embeddings,
        vocab_size=c.vocab_size,
    )


def pieces(processor) -> list[str]:
    """Vocabulary pieces in id order (`<0xXX>` byte pieces and `<|…|>` special tokens
    included)."""
    tokenizer = processor.tokenizer
    return tokenizer.convert_ids_to_tokens(list(range(len(tokenizer))))


def vocabulary_file(processor, out: Path) -> Path:
    """Writes the pieces in id order, one per line (`vocab.sentencepiece`)."""
    out.write_text("".join(f"{piece}\n" for piece in pieces(processor)), encoding="utf-8")
    return out


def prompts(processor) -> dict[str, list[int]]:
    """Language -> the decoder prompt (`CohereAsrProcessor.get_decoder_prompt_ids`, with
    punctuation)."""
    return {code: [int(i) for i in processor.get_decoder_prompt_ids(code)] for code in LANGUAGES}


def mel_filters(processor) -> np.ndarray:
    """The feature extractor's mel filter bank `[n_mels, n_fft / 2 + 1]` (librosa, Slaney)."""
    return processor.feature_extractor.mel_filters.numpy().astype(np.float32)


def generate(processor, model, audio: np.ndarray, language: str = DEFAULT_LANGUAGE) -> tuple[str, list[list[int]]]:
    """The reference transcription of `audio`: text (chunks reassembled) and each chunk's
    generated tokens (without the prompt and end-of-text), greedy."""
    import torch

    inputs = processor(audio, sampling_rate=16_000, return_tensors="pt", language=language)
    chunk_index = inputs.pop("audio_chunk_index")
    prompt = inputs["decoder_input_ids"].shape[1]
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=model.config.max_position_embeddings - prompt)
    eos = model.generation_config.eos_token_id
    tokens = []
    for row in out:
        generated = [int(t) for t in row[prompt:]]
        tokens.append(generated[: generated.index(eos)] if eos in generated else generated)
    text = processor.decode(out, skip_special_tokens=True, audio_chunk_index=chunk_index, language=language)
    return (text[0] if isinstance(text, list) else text), tokens
