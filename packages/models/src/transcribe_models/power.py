"""Power and energy per transcription of model packages, from `powermetrics` while the
Rust `bench` example transcribes a clip in a loop.

    uv run transcribe-power models/parakeet-tdt-0.6b-v3 models/whisper-large-v3 \\
        [--audio testdata/jfk.wav,testdata/dictation] [--loop 40] [--samples 25]

Needs passwordless `sudo` for `/usr/bin/powermetrics` and a release build of the example
(`cargo build --release -p transcribe-model-darwin --example bench`). Idle power is
measured first. For each package and clip (or directory of clips, transcribed in turn,
e.g. `testdata/dictation` from `transcribe-eval --set dictation`), `bench --loop` loads the
package, warms up, prints `{"ready": true}`, then transcribes repeatedly; `powermetrics`
samples CPU, GPU and Neural Engine power every second while it does. Energy per
transcription = mean combined power × loop time / transcriptions, in total and above idle.
Run on an otherwise idle machine on AC power; every row of a table must come from the same
machine class.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
from pathlib import Path

from transcribe_models import paths


def powermetrics(samples: int) -> dict[str, float]:
    out = subprocess.run(
        ["sudo", "-n", "/usr/bin/powermetrics", "--samplers", "cpu_power,gpu_power,ane_power", "-i", "1000"]
        + ["-n", str(samples)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    patterns = {
        "cpu": r"^CPU Power: (\d+) mW",
        "gpu": r"^GPU Power: (\d+) mW",
        "ane": r"^ANE Power: (\d+) mW",
        "combined": r"^Combined Power \(CPU \+ GPU \+ ANE\): (\d+) mW",
    }
    return {key: statistics.mean(float(v) for v in re.findall(p, out, re.M)) for key, p in patterns.items()}


def measure(bench: Path, package: Path, clip: str, loop: float, samples: int, boost: bool = True) -> dict:
    """Loops `bench` on `clip` and samples power once it is warmed up."""
    command = [str(bench), "--loop", str(loop), "--audio", clip, str(package)]
    if not boost:
        command.insert(1, "--no-boost")
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    assert process.stdout is not None
    for line in process.stdout:
        if '"ready"' in line:
            break
    else:
        raise RuntimeError(f"{package.name}: bench exited before warming up")
    power = powermetrics(samples)
    out, _ = process.communicate()
    result = json.loads(next(line for line in out.splitlines() if "loop_transcriptions" in line))
    if result["loop_seconds"] < samples:
        raise RuntimeError(f"{package.name}: the loop ended before the power samples")
    return {**power, "seconds": result["loop_seconds"] / result["loop_transcriptions"]}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="transcribe-power", description=__doc__.split("\n\n")[0])
    parser.add_argument("packages", nargs="+", type=Path)
    parser.add_argument("--audio", default="testdata/jfk.wav,testdata/dictation")
    parser.add_argument("--loop", type=float, default=40.0, help="seconds of transcription per row")
    parser.add_argument("--samples", type=int, default=25, help="power samples (s) per row, below --loop")
    parser.add_argument("--no-boost", action="store_true", help="without the busy CPU core (DARWIN-0003)")
    parser.add_argument("--bench", type=Path, help="the bench binary (default: target/release/examples/bench)")
    args = parser.parse_args(argv)
    bench = args.bench or paths.repo_root() / "target/release/examples/bench"
    idle = powermetrics(15)
    print("Idle: " + ", ".join(f"{k} {idle[k]:.0f} mW" for k in ("cpu", "gpu", "ane", "combined")) + "\n")
    columns = "ms per transcription | CPU mW | GPU mW | ANE mW | combined mW | J per transcription | J above idle"
    print(f"| package | clip | {columns} |")
    print("|---|---|---|---|---|---|---|---|---|")
    for clip in args.audio.split(","):
        for package in args.packages:
            p = measure(bench, package, clip, args.loop, args.samples, boost=not args.no_boost)
            energy = p["combined"] * p["seconds"] / 1000
            above = (p["combined"] - idle["combined"]) * p["seconds"] / 1000
            print(
                f"| {package.name} | {Path(clip).stem} | {p['seconds'] * 1e3:.0f} | {p['cpu']:.0f} | {p['gpu']:.0f} | "
                f"{p['ane']:.0f} | {p['combined']:.0f} | {energy:.3f} | {above:.3f} |",
                flush=True,
            )


if __name__ == "__main__":
    main()
