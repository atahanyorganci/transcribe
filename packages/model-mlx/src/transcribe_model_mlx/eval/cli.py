"""`transcribe-eval`: word error rate and speed of model packages on an evaluation set.

    transcribe-eval models/whisper-small models/whisper-small-q8 --set librispeech-20 \\
        --reference --baseline whisper-small

Packages are decoded with the Python twins of the Rust decoders. `--reference` also runs the
reference implementation for each package's checkpoint, float32 and greedy: openai-whisper
(`openai/<checkpoint>`) or NVIDIA NeMo (`nemo/<checkpoint>`). Per-utterance reports go to
`testdata/eval/<set>/<name>.json`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from transcribe_model_mlx.eval import datasets, runner, wer


def _table(runs: list[runner.Run], baseline: runner.Run | None) -> str:
    header = f"{'name':<28} {'WER':>7} {'sub':>5} {'del':>5} {'ins':>5} {'RTF':>8} {'tok/s':>7}"
    timestamps = any(run.timestamps for run in runs)
    if timestamps:
        header += f" {'segments':>8}"
    if baseline:
        header += f"  ΔWER vs {baseline.name} [95% CI]"
        if timestamps:
            header += "  boundary Δ (median)"
    lines = [header, "-" * len(header)]
    for run in runs:
        s = run.summary()
        line = (
            f"{run.name:<28} {s['wer'] * 100:>6.2f}% {s['substitutions']:>5} {s['deletions']:>5} "
            f"{s['insertions']:>5} {s['real_time_factor']:>8.4f} {s['tokens_per_second']:>7.0f}"
        )
        if timestamps:
            line += f" {sum(len(r.segments) for r in run.results):>8}"
        if baseline and run is not baseline:
            delta, low, high = wer.bootstrap_delta(
                [r.errors for r in run.results], [r.errors for r in baseline.results]
            )
            line += f"  {delta * 100:+.2f} pp [{low * 100:+.2f}, {high * 100:+.2f}]"
            boundary = runner.boundary_delta(run, baseline) if timestamps else None
            if boundary is not None:
                line += f"  {boundary:.2f} s"
        lines.append(line)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="transcribe-eval", description=__doc__.split("\n")[0])
    parser.add_argument("packages", nargs="*", type=Path, help="package directories")
    parser.add_argument("--set", default="librispeech-20", choices=sorted(datasets.SETS))
    parser.add_argument("--device", default="gpu", choices=["gpu", "cpu"])
    parser.add_argument("--language", default="en", help="spoken language, or `auto` to detect it")
    parser.add_argument(
        "--timestamps", action="store_true", help="long-form decoding with timestamps (whisper.transcribe)"
    )
    parser.add_argument(
        "--short-windows",
        action="store_true",
        help="also run each package encoding short windows at 10/20 s instead of 30 s",
    )
    parser.add_argument("--reference", action="store_true", help="also run openai-whisper for each checkpoint")
    parser.add_argument("--reference-device", default="cpu", help="PyTorch device for --reference")
    parser.add_argument(
        "--baseline", help="run name to compare against (package name, openai/<checkpoint> or nemo/<checkpoint>)"
    )
    parser.add_argument("--limit", type=int, help="only the first N utterances")
    parser.add_argument("--reports", type=Path, default=datasets.testdata() / "eval", help="report directory")
    args = parser.parse_args(argv)
    if not args.packages:
        parser.error("give at least one package")

    utterances = datasets.SETS[args.set]()[: args.limit]
    language = None if args.language == "auto" else args.language
    audio = sum(len(u.samples()) for u in utterances) / datasets.SAMPLE_RATE
    print(f"{args.set}: {len(utterances)} utterances, {audio / 60:.1f} min of audio")

    runs: list[runner.Run] = []
    from transcribe_model_mlx.coreml import package as coreml_package

    for directory in args.packages:
        device = "coreml" if coreml_package.is_coreml(directory) else args.device
        print(f"  {directory.name} on {device} …", flush=True)
        runs.append(runner.run_package(directory, utterances, args.device, language, args.timestamps))
        if args.short_windows and runner.architecture_of(directory) == "whisper":
            print(f"  {directory.name} (short windows) on {device} …", flush=True)
            runs.append(runner.run_package(directory, utterances, args.device, language, args.timestamps, True))
    if args.reference:
        for checkpoint in dict.fromkeys(runner.checkpoint_of(d) for d in args.packages):
            source = "nemo" if checkpoint.startswith("parakeet-") else "openai"
            print(f"  {source}/{checkpoint} …", flush=True)
            runs.append(
                runner.run_reference(checkpoint, utterances, args.reference_device, language or "en", args.timestamps)
            )
    mode = "-timestamps" if args.timestamps else ""
    for run in runs:
        file = run.name.replace("/", "-").replace(" (short windows)", "-short-windows")
        run.save(args.reports / f"{args.set}{mode}" / f"{file}.json")

    baseline = None
    if args.baseline:
        baseline = next((r for r in runs if r.name == args.baseline), None)
        if baseline is None:
            parser.error(f"--baseline {args.baseline!r} is not one of {[r.name for r in runs]}")
    print()
    print(_table(runs, baseline))


if __name__ == "__main__":
    main()
