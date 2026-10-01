"""Framework-neutral benchmark driver; mirrors `src/bin/bench.rs` exactly.

A framework harness implements `Runner` (encode / step / argmax / sync primitives over its
own tensor type). `run()` then executes the shared protocol:

* cold: construction time (`load_ms`), first encoder call, first decoder step
  (compilation / autotuning happen here);
* correctness gate: encoder max|Δ| vs the fixture and the greedy transcript;
* workloads `encoder`, `decoder_step`, `decode` (argmax fed back on the device, one sync at
  the end) and `transcribe` (encoder + host-driven greedy loop until EOT).

Results are JSON lines with the same schema as the Rust harness.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Protocol

import numpy as np
from safetensors.numpy import load_file

from common import fixtures_dir

WORKLOADS = ("encoder", "decoder_step", "decode", "transcribe")


class Runner(Protocol):
    """Primitives over a framework's device arrays (`T`)."""

    def mel(self, mel: np.ndarray) -> Any: ...
    def encode(self, mel: Any) -> tuple[Any, Any]: ...
    def empty_cache(self) -> tuple[Any, Any]: ...
    def token(self, token: int) -> Any: ...  # [1, 1] int32
    def offset(self, offset: int) -> Any: ...  # [1] int32
    def step(self, token, offset, self_k, self_v, cross_k, cross_v) -> tuple[Any, Any, Any]: ...
    def argmax_device(self, logits: Any) -> Any: ...  # [1, 1] int32, stays on device
    def argmax_host(self, logits: Any) -> int: ...  # synchronizes
    def to_numpy(self, x: Any) -> np.ndarray: ...
    def sync(self, *arrays: Any) -> None: ...  # wait until `arrays` are computed
    def pipeline(self, *arrays: Any) -> None: ...  # optional: schedule without waiting


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", default="tiny.en")
    parser.add_argument("--workload", default=",".join(WORKLOADS))
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--max-seconds", type=float, default=10.0)
    parser.add_argument("--decode-tokens", type=int, default=128)
    parser.add_argument("--variant", default="adhoc")
    parser.add_argument("--out", type=Path, help="append JSON lines here (stdout if omitted)")


def timing(samples: list[float]) -> dict[str, float]:
    """Same statistics (and quantile rounding) as `stats::Timing` in Rust."""
    s = sorted(samples)
    q = lambda p: s[round((len(s) - 1) * p)]  # noqa: E731
    return {
        "n": len(s),
        "min": s[0],
        "p10": q(0.1),
        "median": q(0.5),
        "p90": q(0.9),
        "max": s[-1],
        "mean": sum(s) / len(s),
    }


def measure(args, fn: Callable[[], None]) -> dict[str, float]:
    for _ in range(args.warmup):
        fn()
    samples: list[float] = []
    start = time.perf_counter()
    while len(samples) < args.iters and (
        len(samples) < 3 or time.perf_counter() - start < args.max_seconds
    ):
        t = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t) * 1e3)
    return timing(samples)


def load_fixture(model: str, clip: str = "jfk") -> tuple[dict[str, np.ndarray], dict]:
    stem = fixtures_dir(model) / clip
    return load_file(str(stem.with_suffix(".safetensors"))), json.loads(
        stem.with_suffix(".json").read_text()
    )


def prefill(r: Runner, prompt: list[int], cross) -> tuple[Any, Any, Any]:
    self_k, self_v = r.empty_cache()
    logits = None
    for offset, token in enumerate(prompt):
        logits, self_k, self_v = r.step(r.token(token), r.offset(offset), self_k, self_v, *cross)
    return logits, self_k, self_v


def transcribe(r: Runner, cross, prompt: list[int], eot: int, max_tokens: int = 128) -> list[int]:
    logits, self_k, self_v = prefill(r, prompt, cross)
    generated: list[int] = []
    offset = len(prompt)
    while len(generated) < max_tokens:
        token = r.argmax_host(logits)
        if token == eot:
            break
        generated.append(token)
        logits, self_k, self_v = r.step(r.token(token), r.offset(offset), self_k, self_v, *cross)
        offset += 1
    return generated


def decode_fixed(r: Runner, cross, prompt: list[int], n_tokens: int) -> list[Any]:
    logits, self_k, self_v = prefill(r, prompt, cross)
    token = r.argmax_device(logits)
    tokens = [token]
    for i in range(1, n_tokens):
        logits, self_k, self_v = r.step(
            token, r.offset(len(prompt) + i - 1), self_k, self_v, *cross
        )
        token = r.argmax_device(logits)
        r.pipeline(token, self_k, self_v)
        tokens.append(token)
    return tokens


def run(runner_factory: Callable[[], Runner], base: dict, args) -> list[dict]:
    fixture, meta = load_fixture(args.model)
    prompt = list(meta["special"]["prompt"])
    eot = int(meta["special"]["eot"])
    reference = [int(t) for t in fixture["generated"]]
    workloads = [w for w in args.workload.split(",") if w]
    records: list[dict] = []

    def record(workload: str, **extra) -> dict:
        return {**base, "workload": workload, "dtype": "f32", "batch": 1, **extra}

    t = time.perf_counter()
    r = runner_factory()
    load_ms = (time.perf_counter() - t) * 1e3
    mel = r.mel(fixture["mel"])
    r.sync(mel)
    t = time.perf_counter()
    cross = r.encode(mel)
    r.sync(*cross)
    first_encoder_ms = (time.perf_counter() - t) * 1e3
    t = time.perf_counter()
    out = r.step(r.token(prompt[0]), r.offset(0), *r.empty_cache(), *cross)
    r.sync(*out)
    first_step_ms = (time.perf_counter() - t) * 1e3

    k, v = (r.to_numpy(x) for x in cross)
    encoder_err = float(
        max(np.abs(k - fixture["cross_k"]).max(), np.abs(v - fixture["cross_v"]).max())
    )
    generated = transcribe(r, cross, prompt, eot)
    gate = {
        "valid": bool(encoder_err <= 1e-2 and generated == reference),
        "encoder_max_abs": encoder_err,
        "transcript_matches": generated == reference,
    }
    cold = {"load_ms": load_ms, "first_encoder_ms": first_encoder_ms, "first_step_ms": first_step_ms}
    cold.update(getattr(r, "extra_cold", {}))
    records.append(record("cold", cold=cold, **gate))

    for workload in workloads:
        tokens = None
        if workload == "encoder":

            def fn():
                r.sync(*r.encode(mel))

        elif workload == "decoder_step":
            _, self_k, self_v = prefill(r, prompt, cross)
            state = {"k": self_k, "v": self_v, "offset": len(prompt)}
            token = r.token(prompt[0])
            tokens = 1

            def fn():
                logits, state["k"], state["v"] = r.step(
                    token, r.offset(state["offset"]), state["k"], state["v"], *cross
                )
                r.sync(logits, state["k"], state["v"])
                state["offset"] = len(prompt) + (state["offset"] + 1) % 256

        elif workload == "decode":
            tokens = args.decode_tokens

            def fn():
                r.sync(*decode_fixed(r, cross, prompt, args.decode_tokens))

        elif workload == "transcribe":
            tokens = len(reference)

            def fn():
                out = transcribe(r, r.encode(mel), prompt, eot)
                assert len(out) == len(reference)

        else:
            raise ValueError(f"unknown workload {workload}")

        stats = measure(args, fn)
        print(
            f"{base['config']:<28} {workload:<13} median {stats['median']:>9.3f} ms  "
            f"p10 {stats['p10']:>9.3f}  p90 {stats['p90']:>9.3f}  (n={stats['n']})"
            + ("" if gate["valid"] else "  INVALID"),
            file=sys.stderr,
        )
        records.append(
            record(workload, timing_ms=stats, tokens=tokens, warmup=args.warmup, **gate)
        )
    return records


def emit(records: list[dict], out: Path | None) -> None:
    lines = "".join(json.dumps(rec) + "\n" for rec in records)
    if out is None:
        sys.stdout.write(lines)
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("a") as file:
            file.write(lines)


def fail(base: dict, error: BaseException, out: Path | None) -> None:
    """Record a configuration that could not run (e.g. unsupported compile path)."""
    message = f"{type(error).__name__}: {error}".splitlines()[0][:500]
    print(f"{base['config']}: FAILED {message}", file=sys.stderr)
    emit([{**base, "workload": "error", "error": message, "valid": False}], out)
