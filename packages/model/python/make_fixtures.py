"""Produce reference inputs/outputs used to verify every implementation.

Writes `artifacts/fixtures/<model>/<clip>.safetensors` and `<clip>.json`:

* `mel`            `[1, n_mels, 3000]` f32 log-mel input (audio padded to 30 s)
* `cross_k/v`      `[L, 1, 1500, D]`   encoder outputs
* `step_logits`    `[S, n_vocab]`      decoder logits for every step (prompt + generated)
* `tokens`         `[S]`               tokens fed to the decoder at each step (int64)
* `generated`      `[G]`               greedy tokens (int64), without the prompt/EOT

Usage: uv run make_fixtures.py [--model tiny.en]
"""

from __future__ import annotations

import argparse

import numpy as np
import torch
import whisper
from safetensors.numpy import save_file

import whisper_static as ws
from common import audio_dir, download, fixtures_dir, write_json

CLIPS = {
    "jfk": "https://github.com/openai/whisper/raw/main/tests/jfk.flac",
}


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="tiny.en")
    parser.add_argument("--clip", default="jfk", choices=sorted(CLIPS))
    parser.add_argument("--max-tokens", type=int, default=128)
    args = parser.parse_args()

    torch.manual_seed(0)
    model = ws.load(args.model)
    special = ws.special_tokens(model)
    encoder = ws.Encoder(model).eval()
    step = ws.DecoderStep(model).eval()

    audio_path = download(CLIPS[args.clip], audio_dir() / f"{args.clip}.flac")
    audio = whisper.pad_or_trim(whisper.load_audio(str(audio_path)))
    mel = whisper.log_mel_spectrogram(audio, n_mels=model.dims.n_mels).unsqueeze(0)
    assert mel.shape == (1, model.dims.n_mels, 3000), mel.shape

    # Static graphs must agree with the stock openai-whisper implementation.
    cross_k, cross_v = encoder(mel)
    audio_features = model.encoder(mel)
    ref_k = torch.stack([b.cross_attn.key(audio_features) for b in model.decoder.blocks])
    ref_v = torch.stack([b.cross_attn.value(audio_features) for b in model.decoder.blocks])
    enc_err = max((cross_k - ref_k).abs().max().item(), (cross_v - ref_v).abs().max().item())
    print(f"encoder  max|static - whisper| = {enc_err:.3e}")
    assert enc_err < 1e-3, enc_err

    generated, step_logits = ws.greedy_decode(
        model, encoder, step, mel, special, max_tokens=args.max_tokens
    )
    fed = list(special.prompt) + generated
    ref_logits = model.decoder(torch.tensor([fed]), audio_features)[0]
    dec_err = (step_logits - ref_logits).abs().max().item()
    print(f"decoder  max|static - whisper| = {dec_err:.3e}")
    assert dec_err < 1e-2, dec_err

    text = ws.decode_text(model, generated)
    stock = whisper.decode(
        model,
        mel[0],
        whisper.DecodingOptions(language="en", without_timestamps=True, fp16=False),
    )
    print(f"static greedy : {text!r}")
    print(f"whisper.decode: {stock.text!r}")

    out = fixtures_dir(args.model)
    out.mkdir(parents=True, exist_ok=True)
    save_file(
        {
            "mel": mel.numpy(),
            "cross_k": cross_k.numpy(),
            "cross_v": cross_v.numpy(),
            "step_logits": step_logits.numpy(),
            "tokens": np.asarray(fed, dtype=np.int64),
            "generated": np.asarray(generated, dtype=np.int64),
        },
        str(out / f"{args.clip}.safetensors"),
    )
    d = model.dims
    write_json(
        out / f"{args.clip}.json",
        {
            "model": args.model,
            "clip": args.clip,
            "dims": {k: getattr(d, k) for k in d.__dataclass_fields__},
            "special": special.to_dict(),
            "text": text,
            "whisper_decode_text": stock.text,
            "n_steps": len(fed),
        },
    )
    print(f"wrote {out}/{args.clip}.{{safetensors,json}}")


if __name__ == "__main__":
    main()
