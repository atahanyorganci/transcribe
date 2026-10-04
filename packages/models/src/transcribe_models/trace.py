"""Where Core ML's time goes inside predictions, from Instruments: the Neural Engine's
hardware time per prediction of each compiled function, and the CPU's hottest frames, while
the Rust `bench` example transcribes clips in a loop.

    uv run transcribe-trace models/parakeet-tdt-0.6b-v3 [--audio testdata/dictation] [--loop 10]

Records `bench --loop` with `xctrace` (Xcode's Instruments, "Core AI" template), then reads
two tables of the trace: `ane-hw-intervals` (one interval per Neural Engine program run,
labelled with the model's function, e.g. `encoder_audio_240000__Op2_AneInference
Prediction`) and `time-profile` (1 ms CPU samples with call stacks). Samples before
`--skip` seconds (loading and warming up) are left out. Neither table needs a GUI. The
busy CPU core of DARWIN-0003 is off unless `--boost`. Needs a
release build of the example (`cargo build --release -p transcribe-model-darwin --example
bench`); the trace is kept with `--keep PATH`.
"""

from __future__ import annotations

import argparse
import collections
import re
import shutil
import statistics
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

from transcribe_models import paths


def export(trace: Path, schema: str) -> ET.Element:
    xpath = f'/trace-toc/run[@number="1"]/data/table[@schema="{schema}"]'
    out = subprocess.run(
        ["xcrun", "xctrace", "export", "--input", str(trace), "--xpath", xpath],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return ET.fromstring(out)


class Refs:
    """xctrace's exports store repeated values once (`id`) and refer to them (`ref`)."""

    def __init__(self):
        self.ids: dict[str, ET.Element] = {}

    def add(self, row: ET.Element) -> None:
        for el in row.iter():
            if "id" in el.attrib:
                self.ids[el.attrib["id"]] = el

    def __call__(self, el: ET.Element | None) -> ET.Element | None:
        return self.ids[el.attrib["ref"]] if el is not None and "ref" in el.attrib else el


def neural_engine(trace: Path, skip: float) -> dict[str, list[float]]:
    """Hardware milliseconds of every Neural Engine prediction, by program label."""
    root, refs = export(trace, "ane-hw-intervals"), Refs()
    out: dict[str, list[float]] = collections.defaultdict(list)
    for row in root.iter("row"):
        refs.add(row)
        start, duration, label = (refs(row.find(tag)) for tag in ("start-time", "duration", "formatted-label"))
        if start is None or duration is None or label is None or int(start.text) / 1e9 < skip:
            continue
        name = label.attrib.get("fmt", "")
        if name.endswith(" Prediction"):
            out[name.removesuffix(" Prediction")].append(int(duration.text) / 1e6)
    return out


def cpu(trace: Path, skip: float) -> tuple[int, collections.Counter, collections.Counter]:
    """CPU samples after `skip` s: their count, and samples per leaf frame and per frame
    anywhere in the stack (frames named with their binary when unsymbolicated)."""
    root, refs = export(trace, "time-profile"), Refs()
    leaf, inclusive, total = collections.Counter(), collections.Counter(), 0
    for row in root.iter("row"):
        refs.add(row)
        time, stack = refs(row.find("sample-time")), refs(row.find("tagged-backtrace"))
        if time is None or stack is None or int(time.text) / 1e9 < skip:
            continue
        names = []
        for frame in stack:
            if frame.tag != "frame":
                continue
            frame = refs(frame)
            name = frame.attrib.get("name", "?")
            binary = refs(frame.find("binary"))
            if re.fullmatch(r"0x[0-9a-f]+", name) and binary is not None:
                name = f"{name} ({binary.attrib.get('name', '?')})"
            names.append(name)
        if not names:
            continue
        total += 1
        leaf[names[0]] += 1
        inclusive.update(set(names))
    return total, leaf, inclusive


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="transcribe-trace", description=__doc__.split("\n\n")[0])
    parser.add_argument("package", type=Path)
    parser.add_argument("--audio", default="testdata/dictation", help="a clip or a directory of clips")
    parser.add_argument("--loop", type=float, default=10.0, help="seconds of transcription")
    parser.add_argument("--skip", type=float, default=5.0, help="seconds of the trace to leave out")
    parser.add_argument("--top", type=int, default=15)
    parser.add_argument("--keep", type=Path, help="keep the trace here")
    parser.add_argument(
        "--boost", action="store_true", help="keep the busy CPU core (DARWIN-0003), which fills the CPU samples"
    )
    args = parser.parse_args(argv)
    bench = paths.repo_root() / "target/release/examples/bench"
    with tempfile.TemporaryDirectory() as tmp:
        trace = Path(tmp) / "run.trace"
        command = ["xcrun", "xctrace", "record", "--template", "Core AI", "--output", str(trace), "--launch", "--"]
        command += [str(bench), "--loop", str(args.loop), "--audio", args.audio, str(args.package)]
        if not args.boost:
            command.insert(command.index("--loop"), "--no-boost")
        subprocess.run(command, check=True, capture_output=True)
        if args.keep:
            shutil.copytree(trace, args.keep, dirs_exist_ok=True)
        ane = neural_engine(trace, args.skip)
        total, leaf, inclusive = cpu(trace, args.skip)
    print(f"Neural Engine predictions after {args.skip:g} s ({args.package.name}):\n")
    print("| program | predictions | median ms | p90 ms | total ms |")
    print("|---|---|---|---|---|")
    for name, times in sorted(ane.items(), key=lambda kv: -sum(kv[1])):
        times.sort()
        p90 = times[min(len(times) - 1, int(0.9 * len(times)))]
        print(f"| {name} | {len(times)} | {statistics.median(times):.3f} | {p90:.3f} | {sum(times):.0f} |")
    print(f"\nCPU samples (1 ms) after {args.skip:g} s: {total}\n")
    for title, counter in (("leaf", leaf), ("anywhere in the stack", inclusive)):
        print(f"| frame ({title}) | samples | share |")
        print("|---|---|---|")
        for name, n in counter.most_common(args.top):
            print(f"| `{name[:100]}` | {n} | {100 * n / max(total, 1):.1f} % |")
        print()


if __name__ == "__main__":
    main()
