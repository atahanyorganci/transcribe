"""Summarize a benchmark session into markdown.

Usage: uv run report.py artifacts/results/<stamp>   (writes summary.md next to results.jsonl)
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

WORKLOADS = {
    "encoder": "Encoder: mel [1,80,3000] → cross K/V",
    "decoder_step": "Decoder step: 1 token, 448-slot KV cache",
    "decode": "Decode: prompt + N greedy tokens, argmax fed back on device",
    "transcribe": "Transcribe JFK (11 s): encoder + greedy until EOT, host sync per token",
}
# `ane` = Core ML allowed to use the Neural Engine (compute units ALL / CPU+ANE).
DEVICE_ORDER = {"gpu": 0, "ane": 1, "coreml": 1, "cpu": 2}
BASELINE = {
    "gpu": "py/torch/eager/mps",
    "ane": "py/torch/eager/mps",
    "coreml": "py/torch/eager/mps",
    "cpu": "py/torch/eager/cpu",
}
# Route label for the summary table: `rust/<route>/...` or `py/<framework>/...`.
ROUTES = {
    "rust/burn": "Burn (burn-onnx codegen)",
    "rust/ort": "ONNX → ONNX Runtime (`ort`)",
    "rust/tract": "ONNX → tract",
    "rust/aoti": "PyTorch AOTInductor `.pt2` → libtorch shim",
    "rust/torchscript": "TorchScript `.pt` → libtorch shim",
    "rust/mlx": "MLX `.mlxfn` → mlx-c",
    "rust/coreml": "Core ML `.mlmodelc` → objc2-core-ml",
    "rust/executorch": "ExecuTorch `.pte` → `executorch`",
    "py/torch": "*Python: PyTorch*",
    "py/mlx": "*Python: MLX*",
}


def route(name: str) -> str:
    return "/".join(name.split("/")[:2])


def median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def fmt(value, digits=2):
    if value is None:
        return "–"
    if value >= 100:
        return f"{value:,.0f}"
    if value >= 10:
        return f"{value:.1f}"
    return f"{value:.{digits}f}"


def route_summary(rows, cold, device) -> list[str]:
    """Best configuration per route and device class for each workload."""
    med = lambda runs: median(t["timing_ms"]["median"] for t in runs)  # noqa: E731
    groups: dict[tuple[str, str], set[str]] = defaultdict(set)
    for name, _ in rows:
        cls = "cpu" if device[name] == "cpu" else "gpu/ane"
        groups[(route(name), cls)].add(name)
    out = [
        "## Summary: best configuration per route",
        "",
        "Fastest valid configuration of each route per device class (GPU/ANE vs CPU), per workload. "
        "Decode = 128 greedy tokens (tokens/s); transcribe = JFK clip end to end; cold = weights "
        "load + first encoder + first decoder step of the transcribe-best configuration "
        "(fresh caches).",
        "",
        "| Route | Device | Encoder ms | Decoder step ms | Decode tok/s | Transcribe ms | Cold ms | Best transcribe config |",
        "|---|---|---|---|---|---|---|---|",
    ]
    order = list(ROUTES)
    for (r, cls), names in sorted(groups.items(), key=lambda kv: (kv[0][1] != "gpu/ane", order.index(kv[0][0]) if kv[0][0] in order else 99)):
        def best(workload):
            cands = [(med(rows[(n, workload)]), n) for n in names if (n, workload) in rows]
            return min(cands) if cands else (None, None)

        enc, _ = best("encoder")
        step, _ = best("decoder_step")
        dec, _ = best("decode")
        tr, tr_name = best("transcribe")
        tokens = next((t.get("tokens") for n in names for t in rows.get((n, "decode"), [])), None)
        fresh = [c["cold"] for c in cold.get(tr_name, []) if c["round"] == 0]
        cold_ms = sum(fresh[0].get(k, 0) for k in ("load_ms", "first_encoder_ms", "first_step_ms")) if fresh else None
        out.append(
            f"| {ROUTES.get(r, r)} | {cls} | {fmt(enc)} | {fmt(step)} | "
            f"{fmt(tokens / (dec / 1e3)) if dec and tokens else '–'} | {fmt(tr)} | {fmt(cold_ms)} | "
            f"`{tr_name.split('/', 2)[-1] if tr_name else '–'}` |"
        )
    return out + [""]


def main() -> None:
    session = Path(sys.argv[1])
    records = [json.loads(line) for line in (session / "results.jsonl").read_text().splitlines()]
    meta = json.loads((session / "meta.json").read_text()) if (session / "meta.json").exists() else {}

    invalid = {(r["name"], r["round"]) for r in records if not r.get("valid", False)}
    rows: dict[tuple[str, str], list[dict]] = defaultdict(list)
    cold: dict[str, list[dict]] = defaultdict(list)
    compile_: dict[str, dict] = {}
    device: dict[str, str] = {}
    errors: list[str] = []
    for r in records:
        name = r["name"]
        if r["workload"] == "error":
            errors.append(f"`{name}` round {r['round']}: {r.get('error', '?')}")
            continue
        if r["workload"] == "compile":
            compile_[name] = r["compile"]
            continue
        device[name] = r["device"] if r["device"] in DEVICE_ORDER else "gpu"
        if (name, r["round"]) in invalid:
            continue
        if r["workload"] == "cold":
            cold[name].append(r)
        else:
            rows[(name, r["workload"])].append(r)

    out: list[str] = [f"# Whisper tiny.en benchmark — {session.name}", ""]
    if meta:
        v = meta.get("versions", {})
        out += [
            f"- **Machine**: {meta.get('cpu')} ({meta['cores']['performance']}P+{meta['cores']['efficiency']}E CPU), "
            f"{meta.get('memory_gb')} GB, macOS {meta.get('os')}; {meta.get('power')}; "
            f"{' '.join(str(meta.get('powermode', '')).split())}",
            f"- **Versions**: burn {v.get('burn')}, burn-onnx {v.get('burn-onnx')}, torch {v.get('torch')}, "
            f"mlx {v.get('mlx')}, onnxruntime {v.get('onnxruntime')}; {v.get('rust-toolchain')}",
            f"- **Protocol**: {meta.get('rounds')} round(s) × fresh process per config, shuffled order; "
            f"{meta.get('warmup')} warm-up + ≤{meta.get('iters')} timed iterations (≤{meta.get('max_seconds')} s) "
            f"per workload; f32, batch 1; git `{meta.get('git')}`",
            "- **Values**: median of per-round medians (ms); p10–p90 are medians of per-round "
            "percentiles; `× torch` = PyTorch eager on the same device class ÷ this config "
            "(>1 is faster).",
            *([f"- **Note**: {meta['note']}"] if meta.get("note") else []),
            "",
        ]

    out += route_summary(rows, cold, device)

    for workload, title in WORKLOADS.items():
        names = sorted(
            {n for (n, w) in rows if w == workload},
            key=lambda n: (DEVICE_ORDER[device[n]], median(t["timing_ms"]["median"] for t in rows[(n, workload)])),
        )
        if not names:
            continue
        out += [f"## {title}", ""]
        tokens_col = workload in ("decode", "transcribe")
        header = "| Config | Device | Median ms | p10–p90 ms |" + (" tokens/s |" if tokens_col else "") + " × torch | Rounds |"
        out += [header, "|" + "---|" * (header.count("|") - 1)]
        for name in names:
            runs = rows[(name, workload)]
            med = median(t["timing_ms"]["median"] for t in runs)
            p10 = median(t["timing_ms"]["p10"] for t in runs)
            p90 = median(t["timing_ms"]["p90"] for t in runs)
            base_runs = rows.get((BASELINE[device[name]], workload))
            base = median(t["timing_ms"]["median"] for t in base_runs) if base_runs else None
            ratio = f"{base / med:.2f}" if base and med else "–"
            cells = [f"`{name}`", device[name], fmt(med), f"{fmt(p10)}–{fmt(p90)}"]
            if tokens_col:
                tokens = runs[0].get("tokens")
                cells.append(fmt(tokens / (med / 1e3)) if tokens and med else "–")
            cells += [ratio, str(len(runs))]
            out.append("| " + " | ".join(cells) + " |")
        out.append("")

    if cold:
        out += [
            "## Cold start",
            "",
            "First call in a new process (kernel compilation, autotuning, tracing happen here). "
            "*fresh* = round 0 after clearing autotune/Inductor/CoreML caches; *warm* = median of "
            "later rounds (on-disk caches populated). `load` = weights to device (incl. package "
            "load for AOTI, model compilation for CoreML).",
            "",
            "| Config | Device | load ms | first encoder fresh / warm | first step fresh / warm |",
            "|---|---|---|---|---|",
        ]
        for name in sorted(cold, key=lambda n: (DEVICE_ORDER[device[n]], n)):
            runs = cold[name]
            fresh = [r["cold"] for r in runs if r["round"] == 0]
            warm = [r["cold"] for r in runs if r["round"] > 0]
            f = fresh[0] if fresh else {}
            out.append(
                f"| `{name}` | {device[name]} | {fmt(median(r['cold']['load_ms'] for r in runs))} | "
                f"{fmt(f.get('first_encoder_ms'))} / {fmt(median(c['first_encoder_ms'] for c in warm))} | "
                f"{fmt(f.get('first_step_ms'))} / {fmt(median(c['first_step_ms'] for c in warm))} |"
            )
        out.append("")
    if compile_:
        out += ["## Ahead-of-time compilation (AOTInductor)", ""]
        for name, times in sorted(compile_.items()):
            parts = ", ".join(f"{k.removesuffix('_compile_ms')} {v / 1e3:.1f} s" for k, v in times.items())
            out.append(f"- `{name}`: {parts}")
        out.append("")
    if invalid or errors:
        out += ["## Invalid or failed runs", ""]
        out += [f"- `{n}` round {r}: failed the correctness gate" for n, r in sorted(invalid) if not any(n in e for e in errors)]
        out += [f"- {e}" for e in errors]
        out.append("")

    summary = session / "summary.md"
    summary.write_text("\n".join(out))
    print(summary.read_text())


if __name__ == "__main__":
    main()
