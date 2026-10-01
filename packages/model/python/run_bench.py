"""Runs every benchmark configuration and writes a results session.

Each configuration runs in a fresh process, in a shuffled order per round, for `--rounds`
rounds. Caches that affect cold start are cleared once at the start of the session, so
round 0 measures a truly cold first call and later rounds a warm-cache one:
CubeCL autotune (`target/autotune`), TorchInductor (`TORCHINDUCTOR_CACHE_DIR` per session),
the ONNX Runtime CoreML model cache, and AOTInductor packages (recompiled up front, with the
compile time recorded as a `compile` result).

Output: `artifacts/results/<stamp>/{results.jsonl, meta.json, logs/}` and `summary.md`.

Usage (outside `nix develop`; Rust binaries are built through it unless `--skip-build`):
    uv run run_bench.py [--rounds 3] [--filter REGEX] [--iters 20] [--max-seconds 5]
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from common import ARTIFACTS_DIR, PACKAGE_DIR

REPO = PACKAGE_DIR.parents[1]
PYTHON_DIR = PACKAGE_DIR / "python"
PROFILE = "profiling"

# Burn: config name -> (build variant, backend); the best configurations of the Burn study
# (all variants: scripts/variants.sh). The plain `wgsl` variant fails verification.
BURN = {
    "flex": ("eager", "flex"),
    "flex-amx": ("blas", "flex"),
    "cpu-fused": ("fused", "cpu"),
    "metal-autotune": ("autotune", "metal"),
    "metal-fused": ("fused", "metal"),
    "wgpu-fused": ("wgsl-fused", "wgpu"),
}
ONNX = ARTIFACTS_DIR / "onnx" / "tiny.en"
MANUAL_ATTN = ARTIFACTS_DIR / "onnx" / "tiny.en-manual-attn"
COREML = ARTIFACTS_DIR / "coreml" / "tiny.en"
# Rust engines from the `engines` build: config name -> (engine spec, artifact or None).
# CoreML (via ONNX Runtime) and WebGPU use the decomposed-attention export: CoreML cannot
# run the ONNX `Attention` op and would split the graph between CoreML and the CPU.
ENGINES = {
    "ort/cpu": ("ort:cpu", ONNX),
    "ort/cpu-manual-attn": ("ort:cpu", MANUAL_ATTN),
    "ort/coreml-all": ("ort:coreml-all", MANUAL_ATTN),
    "ort/coreml-gpu": ("ort:coreml-gpu", MANUAL_ATTN),
    "ort/coreml-ane": ("ort:coreml-ane", MANUAL_ATTN),
    "ort/webgpu": ("ort:webgpu", MANUAL_ATTN),
    "tract/cpu": ("tract:cpu", ONNX),
    "aoti/cpu": ("aoti:cpu", None),
    "aoti/mps": ("aoti:mps", None),
    "torchscript/cpu": ("torchscript:cpu", None),
    "torchscript/mps": ("torchscript:mps", None),
    "mlx/gpu": ("mlx:gpu", None),
    "mlx/gpu-compiled": ("mlx:gpu-compiled", None),
    "mlx/cpu": ("mlx:cpu", None),
    "mlx/cpu-compiled": ("mlx:cpu-compiled", None),
    "coreml/all-fp32": ("coreml:all", COREML / "fp32"),
    "coreml/gpu-fp32": ("coreml:gpu", COREML / "fp32"),
    "coreml/cpu-fp32": ("coreml:cpu", COREML / "fp32"),
    "coreml/all-fp16": ("coreml:all", COREML / "fp16"),
    "coreml/gpu-fp16": ("coreml:gpu", COREML / "fp16"),
    "coreml/ane-fp16": ("coreml:ane", COREML / "fp16"),
}
# ExecuTorch has its own build (`executorch` variant).
EXECUTORCH = ["xnnpack", "coreml", "mps", "portable"]


@dataclass
class Config:
    name: str
    cmd: list[str]
    env: dict[str, str] = field(default_factory=dict)
    cwd: Path = PYTHON_DIR


def bench_binary(variant: str) -> str:
    return str(REPO / "target" / "variants" / variant / PROFILE / "bench")


def configs(session: Path) -> list[Config]:
    """`rust/...`: engines driven from Rust; `py/...`: Python references."""
    uv = ["uv", "run", "--quiet"]
    inductor = {"TORCHINDUCTOR_CACHE_DIR": str(session / "inductor-cache")}
    out: list[Config] = []
    for name, (variant, backend) in BURN.items():
        cmd = [bench_binary(variant), "--engine", f"burn:{backend}", "--variant", variant]
        out.append(Config(f"rust/burn/{name}", cmd, cwd=REPO))
    for name, (spec, artifact) in ENGINES.items():
        cmd = [bench_binary("engines"), "--engine", spec, "--variant", "engines"]
        if artifact is not None:
            cmd += ["--artifact", str(artifact)]
        out.append(Config(f"rust/{name}", cmd, cwd=REPO))
    for delegate in EXECUTORCH:
        cmd = [bench_binary("executorch"), "--engine", f"executorch:{delegate}", "--variant", "executorch"]
        out.append(Config(f"rust/executorch/{delegate}", cmd, cwd=REPO))
    for device, mode in [("cpu", "eager"), ("mps", "eager"), ("mps", "aoti")]:
        cmd = [*uv, "bench_torch.py", "--device", device, "--mode", mode]
        out.append(Config(f"py/torch/{mode}/{device}", cmd, env=inductor))
    out.append(Config("py/mlx/compile/gpu", [*uv, "bench_mlx.py", "--device", "gpu", "--mode", "compile"]))
    return out


def sh(cmd: list[str] | str) -> str:
    try:
        return subprocess.run(
            cmd, shell=isinstance(cmd, str), capture_output=True, text=True, timeout=60
        ).stdout.strip()
    except Exception as error:  # noqa: BLE001
        return f"<{error}>"


def machine_meta() -> dict:
    versions = sh(
        [
            "uv", "run", "--quiet", "--directory", str(PYTHON_DIR), "python", "-c",
            "import json, torch, mlx.core as mx, onnxruntime as ort, numpy as np;"
            "print(json.dumps({'torch': torch.__version__, 'mlx': mx.__version__,"
            " 'onnxruntime': ort.__version__, 'numpy': np.__version__}))",
        ]
    )
    lock = (REPO / "Cargo.lock").read_text()
    burn = re.search(r'name = "burn"\nversion = "([^"]+)"', lock)
    burn_onnx = re.search(r'name = "burn-onnx"\nversion = "([^"]+)"', lock)
    return {
        "date": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "git": sh(["git", "-C", str(REPO), "describe", "--always", "--dirty"]),
        "os": sh("sw_vers -productVersion") + " (" + sh("sw_vers -buildVersion") + ")",
        "cpu": sh("sysctl -n machdep.cpu.brand_string"),
        "cores": {
            "performance": sh("sysctl -n hw.perflevel0.physicalcpu"),
            "efficiency": sh("sysctl -n hw.perflevel1.physicalcpu"),
        },
        "memory_gb": int(sh("sysctl -n hw.memsize") or 0) // 2**30,
        "gpu": sh("system_profiler SPDisplaysDataType | grep -E 'Chipset|Total Number of Cores'"),
        "power": sh("pmset -g batt | head -1"),
        "powermode": sh("pmset -g | grep -i powermode"),
        "thermal": sh("pmset -g therm"),
        "versions": {
            **(json.loads(versions) if versions.startswith("{") else {"python": versions}),
            "burn": burn and burn.group(1),
            "burn-onnx": burn_onnx and burn_onnx.group(1),
            "rust-toolchain": sh(["grep", "channel", str(REPO / "rust-toolchain.toml")]),
        },
    }


def run_one(config: Config, args, extra: list[str], log: Path, round_: int, sink) -> bool:
    with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as tmp:
        out = Path(tmp.name)
    cmd = [
        *config.cmd,
        *extra,
        "--iters", str(args.iters),
        "--max-seconds", str(args.max_seconds),
        "--warmup", str(args.warmup),
        "--out", str(out),
    ]
    env = {**os.environ, **config.env}
    t = time.perf_counter()
    with log.open("a") as log_file:
        log_file.write(f"\n### round {round_}: {' '.join(cmd)}\n")
        log_file.flush()
        try:
            proc = subprocess.run(
                cmd, cwd=config.cwd, env=env, stdout=log_file, stderr=log_file, timeout=args.timeout
            )
            ok = proc.returncode == 0
        except subprocess.TimeoutExpired:
            ok = False
            log_file.write("TIMEOUT\n")
    wall_s = time.perf_counter() - t
    lines = out.read_text().splitlines() if out.exists() else []
    out.unlink(missing_ok=True)
    if not lines:
        lines = [json.dumps({"workload": "error", "error": "no output (see log)", "valid": False})]
    for line in lines:
        record = json.loads(line)
        record.update(name=config.name, round=round_, process_wall_s=wall_s)
        sink.write(json.dumps(record) + "\n")
    sink.flush()
    return ok


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--filter", default="", help="regex over config names")
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--max-seconds", type=float, default=5.0)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--cooldown", type=float, default=3.0, help="seconds between processes")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()

    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    session = ARTIFACTS_DIR / "results" / stamp
    selected = [c for c in configs(session) if re.search(args.filter, c.name)]
    if args.list:
        print("\n".join(c.name for c in selected))
        return

    if not args.skip_build:
        variants = sorted({Path(c.cmd[0]).parents[1].name for c in selected if c.name.startswith("rust/")})
        if variants:
            subprocess.run(
                ["nix", "develop", "-c", "packages/model/scripts/variants.sh", "build", *variants],
                cwd=REPO,
                check=True,
            )

    (session / "logs").mkdir(parents=True)
    meta = machine_meta()
    meta.update(
        rounds=args.rounds,
        iters=args.iters,
        max_seconds=args.max_seconds,
        warmup=args.warmup,
        seed=args.seed,
        configs=[c.name for c in selected],
    )
    print(f"session {session} ({len(selected)} configs × {args.rounds} rounds)", file=sys.stderr)

    # Cold-start caches: start the session from scratch.
    shutil.rmtree(REPO / "target" / "autotune", ignore_errors=True)
    shutil.rmtree(ARTIFACTS_DIR / "ort-coreml-cache", ignore_errors=True)
    shutil.rmtree(Path.home() / "Library/Caches/cubecl", ignore_errors=True)

    rng = random.Random(args.seed)
    failures: list[str] = []
    with (session / "results.jsonl").open("a") as sink:
        # AOTInductor packages are compiled ahead of time; record that cost once.
        for c in selected:
            if c.name.startswith("py/torch/aoti/"):
                print(f"[prepare] {c.name}", file=sys.stderr)
                log = session / "logs" / (c.name.replace("/", "_") + ".log")
                if not run_one(c, args, ["--prepare"], log, -1, sink):
                    failures.append(f"prepare {c.name}")

        for round_ in range(args.rounds):
            order = selected[:]
            rng.shuffle(order)
            for i, c in enumerate(order):
                print(f"[round {round_} {i + 1}/{len(order)}] {c.name}", file=sys.stderr)
                log = session / "logs" / (c.name.replace("/", "_") + ".log")
                if not run_one(c, args, [], log, round_, sink):
                    failures.append(f"round {round_} {c.name}")
                time.sleep(args.cooldown)

    meta["thermal_after"] = sh("pmset -g therm")
    meta["failures"] = failures
    (session / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    subprocess.run([sys.executable, str(PYTHON_DIR / "report.py"), str(session)], check=False)
    if failures:
        print(f"{len(failures)} failed runs: {failures}", file=sys.stderr)


if __name__ == "__main__":
    main()
