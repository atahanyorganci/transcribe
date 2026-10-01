"""Power and energy per transcription: FluidAudio's Core ML Parakeet v3 (Neural Engine) against
the MLX package (GPU), from `powermetrics` (needs passwordless `sudo`).

    uv run python spikes/coreml-parakeet/power.py <coreml-dir> <mlx-package> [<wav>...]

For each workload and clip: the transcriber loops for `LOOP` seconds; after `SETTLE` seconds
(load and warm-up), `powermetrics` samples CPU, GPU and ANE power every second for `SAMPLES`
seconds. Energy per transcription = mean combined power × loop time / transcriptions, total and
above the idle power measured first. Run on an otherwise idle machine on AC power.
"""

from __future__ import annotations

import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

LOOP, SETTLE, SAMPLES = 40.0, 8, 25
ROOT = Path(__file__).resolve().parents[2]
HARNESS = ROOT / "spikes/coreml-parakeet/.build/release/ParakeetCoreMLBench"
BENCH = ROOT / "target/release/examples/bench"


def powermetrics(samples: int) -> dict[str, float]:
    out = subprocess.run(
        [
            "sudo",
            "-n",
            "/usr/bin/powermetrics",
            "--samplers",
            "cpu_power,gpu_power,ane_power",
            "-i",
            "1000",
            "-n",
            str(samples),
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    values: dict[str, list[float]] = {"cpu": [], "gpu": [], "ane": [], "combined": []}
    for key, pattern in (
        ("cpu", r"^CPU Power: (\d+) mW"),
        ("gpu", r"^GPU Power: (\d+) mW"),
        ("ane", r"^ANE Power: (\d+) mW"),
        ("combined", r"^Combined Power \(CPU \+ GPU \+ ANE\): (\d+) mW"),
    ):
        values[key] = [float(v) for v in re.findall(pattern, out, re.M)]
    return {k: statistics.mean(v) for k, v in values.items()}


def run(command: list[str], label: str, idle: dict[str, float]) -> None:
    env = {k: v for k, v in os.environ.items() if k not in ("DEVELOPER_DIR", "SDKROOT")}
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=env)
    time.sleep(SETTLE)
    power = powermetrics(SAMPLES)
    out, _ = process.communicate()
    loop = json.loads(next(line for line in out.splitlines() if "loop_transcriptions" in line))
    per = loop["loop_seconds"] / loop["loop_transcriptions"]
    energy = power["combined"] * per / 1000  # J per transcription
    above = (power["combined"] - idle["combined"]) * per / 1000
    print(
        f"| {label} | {per * 1e3:.0f} | {power['cpu']:.0f} | {power['gpu']:.0f} | {power['ane']:.0f} | "
        f"{power['combined']:.0f} | {energy:.3f} | {above:.3f} |",
        flush=True,
    )


def main() -> None:
    coreml, package = sys.argv[1], sys.argv[2]
    clips = sys.argv[3:] or ["testdata/jfk.wav", "testdata/librispeech-long.wav"]
    idle = powermetrics(15)
    watts = ", ".join(f"{k} {idle[k]:.0f} mW" for k in ("cpu", "gpu", "ane", "combined"))
    print(f"Idle: {watts}\n")
    columns = "ms per transcription | CPU mW | GPU mW | ANE mW | combined mW | J per transcription | J above idle"
    print(f"| workload | {columns} |")
    print("|---|---|---|---|---|---|---|---|")
    for clip in clips:
        name = Path(clip).stem
        run([str(HARNESS), coreml, "--loop", str(LOOP), clip], f"Core ML ANE (FluidAudio), {name}", idle)
        run(
            [str(BENCH), "--loop", str(LOOP), "--audio", clip, package], f"MLX GPU ({Path(package).name}), {name}", idle
        )


if __name__ == "__main__":
    main()
