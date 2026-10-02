"""OpenAI Whisper: checkpoints and the decoding rules of `whisper.decode` that packages
record in their config."""

from __future__ import annotations

import whisper


def load(name: str) -> whisper.Whisper:
    """An OpenAI checkpoint (`tiny.en`, `large-v3`, …) in float32 on the CPU, in eval mode:
    the reference implementation."""
    return whisper.load_model(name, device="cpu").float().eval()


def decoding_config(reference: whisper.Whisper) -> dict:
    """Special tokens and the token suppression rules of `whisper.decode` (greedy, no timestamps)."""
    multilingual = reference.is_multilingual
    tokenizer = whisper.tokenizer.get_tokenizer(
        multilingual, num_languages=reference.num_languages, language="en", task="transcribe"
    )
    options = whisper.DecodingOptions(language="en", without_timestamps=True, fp16=False)
    task = whisper.decoding.DecodingTask(reference, options)
    languages = dict(zip(tokenizer.all_language_codes, tokenizer.all_language_tokens, strict=True))
    return {
        "multilingual": multilingual,
        "tokens": {
            "eot": tokenizer.eot,
            "sot": tokenizer.sot,
            "transcribe": tokenizer.transcribe,
            "translate": tokenizer.translate,
            "no_timestamps": tokenizer.no_timestamps,
            "no_speech": tokenizer.no_speech,
            "sot_prev": tokenizer.sot_prev,
            "sot_lm": tokenizer.sot_lm,
            "timestamp_begin": tokenizer.timestamp_begin,
        },
        "languages": languages if multilingual else {"en": languages["en"]},
        # SuppressTokens ("-1": non-speech symbols + special tokens) at every step and
        # SuppressBlank (" " and EOT) at the first sampled step.
        "suppress_tokens": [int(t) for t in task._get_suppress_tokens()],
        "suppress_blank": tokenizer.encode(" ") + [tokenizer.eot],
        "max_tokens": reference.dims.n_text_ctx // 2,
    }
