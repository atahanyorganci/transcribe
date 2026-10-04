"""Spike: Whisper's prompt (`<|startoftranscript|>`, language, task) decoded in one call by
a stateless prompt model, against the package's decoder token by token (README.md).

    .venv/bin/python spikes/whisper-prompt/prompt.py <package> <checkpoint> <wav> <out dir> [--steps N]

Exports `prompt_<samples>.mlmodelc` for the window's encoder length into `<out dir>`
(float16, the decoder's 6-bit palettes), then on `<wav>`: the package's front end and
encoder; A, the prompt token by token through the package's decoder; B, the prompt model,
its keys and values written into a fresh decoder state; then N greedy steps from each.
Prints the logits' differences and whether the tokens agree. Time the models with
`packages/coreml/examples/calls`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
import time
import wave
from pathlib import Path

import coremltools as ct
import numpy as np
import torch
import whisper

from transcribe_models import package as cpkg
from transcribe_models import whisper as tw

ATTN_MASK = tw.ATTN_MASK


class Prompt(torch.nn.Module):
    """openai-whisper's `TextDecoder` over `n` tokens at offsets 0 to n - 1 in one call, with a
    window's cross-attention keys and values as inputs: `(tokens [1, n], cross_k, cross_v
    [layers, frames, d]) -> (logits [n, vocab], k, v [layers, n, d])`, every position's
    logits (the first decides language and no speech, the last the first sampled token) and
    the keys and values `Decoder` would leave in its caches at offsets 0 to n - 1."""

    def __init__(self, model: whisper.Whisper, n: int):
        super().__init__()
        d = model.dims
        self.decoder = model.decoder
        self.heads, self.d = d.n_text_head, d.n_text_state
        causal = torch.triu(torch.full((n, n), ATTN_MASK), diagonal=1)
        self.register_buffer("causal", causal.reshape(1, 1, n, n))
        self.n = n

    def forward(self, tokens, cross_k, cross_v):
        dec = self.decoder
        x = dec.token_embedding(tokens) + dec.positional_embedding[: self.n][None]  # [1, n, D]
        ks, vs = [], []
        for i, block in enumerate(dec.blocks):
            h = block.attn_ln(x)
            q, k, v = block.attn.query(h), block.attn.key(h), block.attn.value(h)
            ks.append(k)
            vs.append(v)
            x = x + block.attn.out(tw._attention(q, k, v, self.heads, self.d, self.causal))
            q = block.cross_attn.query(block.cross_attn_ln(x))
            a = tw._attention(q, cross_k[i : i + 1], cross_v[i : i + 1], self.heads, self.d)
            x = x + block.cross_attn.out(a)
            x = x + block.mlp(block.mlp_ln(x))
        return dec.ln(x)[0] @ dec.token_embedding.weight.T, torch.cat(ks), torch.cat(vs)


def export(checkpoint: str, samples: int, n: int, out: Path) -> Path:
    model = whisper.load_model(checkpoint, device="cpu")
    for p in model.parameters():
        p.requires_grad_(False)
    d = model.dims
    frames = samples // tw.HOP_LENGTH // 2
    cross = (d.n_text_layer, frames, d.n_text_state)
    example = (torch.zeros(1, n, dtype=torch.int32), torch.zeros(cross), torch.zeros(cross))
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        package = tw._convert(
            tw._exported(Prompt(model, n), example),
            [
                ct.TensorType("tokens", shape=(1, n), dtype=np.int32),
                ct.TensorType("cross_k", shape=cross, dtype=np.float16),
                ct.TensorType("cross_v", shape=cross, dtype=np.float16),
            ],
            [
                ct.TensorType("logits", dtype=np.float16),
                ct.TensorType("k", dtype=np.float16),
                ct.TensorType("v", dtype=np.float16),
            ],
            ct.precision.FLOAT16,
            tmp / "prompt.mlpackage",
        )
        package = cpkg.compress(package, tmp / "prompt-pal6.mlpackage", "pal6", cpkg.KMeansPalettes(6))
        compiled = out / f"prompt_{samples}.mlmodelc"
        shutil.rmtree(compiled, ignore_errors=True)
        subprocess.run(["xcrun", "coremlcompiler", "compile", str(package), str(tmp)], check=True, capture_output=True)
        shutil.move(tmp / "prompt-pal6.mlmodelc", compiled)
    return compiled


def greedy(
    twin: tw.Whisper, logits: np.ndarray, offset: int, mask: np.ndarray, steps: int
) -> tuple[list[int], list[np.ndarray]]:
    """`steps` plain greedy tokens (no timestamp rules) from `logits` at `offset`."""
    tokens, all_logits = [], []
    for _ in range(steps):
        token = int(np.argmax(logits))
        tokens.append(token)
        if token == twin.config["tokens"]["eot"]:
            break
        logits = twin.step(token, offset, mask)
        all_logits.append(logits)
        offset += 1
    return tokens, all_logits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("package", type=Path)
    ap.add_argument("checkpoint")
    ap.add_argument("wav", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--language", default="en")
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--skip-export", action="store_true")
    args = ap.parse_args()
    config = json.loads((args.package / "config.json").read_text())
    t = config["tokens"]
    prompt = [t["sot"], config["languages"][args.language], t["transcribe"]]
    with wave.open(str(args.wav)) as f:
        audio = np.frombuffer(f.readframes(f.getnframes()), "<i2").astype(np.float32) / 32768.0
    samples = min(b for b in config["audio_buckets"] if b >= len(audio))
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"prompt_{samples}.mlmodelc"
    if not args.skip_export:
        start = time.time()
        path = export(args.checkpoint, samples, len(prompt), args.out)
        print(f"exported {path} in {time.time() - start:.0f} s")

    twin = tw.Whisper(args.package)
    model = ct.models.CompiledMLModel(str(path), ct.ComputeUnit.CPU_AND_NE)
    # A: the package, token by token.
    mask = twin.encode(audio)
    a = [twin.step(token, offset, mask) for offset, token in enumerate(prompt)]
    tokens_a, logits_a = greedy(twin, a[-1], len(prompt), mask, args.steps)
    # B: the prompt model on the encoder's output, its keys and values in a fresh state.
    padded = np.zeros(samples, np.float32)
    padded[: len(audio)] = audio
    enc = twin.encoders[samples].predict({"mel": twin.frontends[samples].predict({"audio": padded})["mel"]})
    out = model.predict({"tokens": np.array([prompt], np.int32), "cross_k": enc["cross_k"], "cross_v": enc["cross_v"]})
    b = np.asarray(out["logits"], np.float32)
    twin.state = twin.decoder.make_state()
    mask = twin.encode(audio)  # cross keys and values into the new state
    d = twin.dims
    for name, rows in (("k_cache", out["k"]), ("v_cache", out["v"])):
        full = np.zeros((d["n_text_layer"], config["decoder_positions"], d["n_text_state"]), np.float32)
        full[:, : len(prompt)] = rows
        twin.state.write_state(name, full)
    tokens_b, logits_b = greedy(twin, b[-1], len(prompt), mask, args.steps)

    def rel(x, y):
        return float(np.max(np.abs(x - y)) / np.max(np.abs(x)))

    print(f"\n{args.package.name}, {args.wav.name} ({len(audio) / 16000:.1f} s, encoder length {samples})")
    print("| | A (token by token) vs B (prompt model) |\n|---|---|")
    for i, name in enumerate(["<|startoftranscript|> logits", "language logits", "first sampled token's logits"]):
        argmax = f"argmax {int(np.argmax(a[i]))} vs {int(np.argmax(b[i]))}"
        print(f"| {name}: max difference / max | {rel(a[i], b[i]):.2e} ({argmax}) |")
    print(
        f"| no-speech probability | {softmax_at(a[0], t['no_speech']):.6f} vs {softmax_at(b[0], t['no_speech']):.6f} |"
    )
    steps = min(len(logits_a), len(logits_b))
    worst = max((rel(x, y) for x, y in zip(logits_a[:steps], logits_b[:steps], strict=True)), default=0.0)
    print(f"| greedy steps after the prompt: logits max difference / max | {worst:.2e} over {steps} steps |")
    print(
        f"| greedy tokens | {'identical' if tokens_a == tokens_b else 'differ'} ({len(tokens_a)} / {len(tokens_b)}) |"
    )
    print("text:", twin.vocab.decode([x for x in tokens_a if x < t["eot"]]))


def softmax_at(logits: np.ndarray, i: int) -> float:
    z = logits.astype(np.float64)
    return float(np.exp(z[i] - z.max()) / np.exp(z - z.max()).sum())


if __name__ == "__main__":
    main()
