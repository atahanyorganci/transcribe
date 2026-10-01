"""`transcribe-export`: exports checkpoints as model packages.

    transcribe-export whisper tiny.en tiny [--device gpu,cpu] [--out models]

Architecture modules are imported on demand, so their heavy dependencies (PyTorch for the
references) only load when used.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from transcribe_model_mlx import package, paths


def _export_whisper(args: argparse.Namespace) -> None:
    from transcribe_model_mlx.export import whisper

    for name in args.models:
        whisper.export(name, args.device, args.out)


def _devices(value: str) -> list[str]:
    devices = value.split(",")
    if unknown := set(devices) - set(package.DEVICES):
        raise argparse.ArgumentTypeError(f"unknown devices {sorted(unknown)} (choose from {package.DEVICES})")
    return devices


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="transcribe-export", description=__doc__.split("\n")[0])
    architectures = parser.add_subparsers(title="architectures", required=True)

    whisper = architectures.add_parser("whisper", help="OpenAI Whisper checkpoints")
    whisper.add_argument("models", nargs="+", help="checkpoint names, e.g. tiny.en tiny base.en large-v3-turbo")
    whisper.set_defaults(run=_export_whisper)

    for subparser in (whisper,):
        subparser.add_argument("--device", type=_devices, default="gpu,cpu", help="devices to export graphs for")
        subparser.add_argument(
            "--out", type=Path, default=paths.models_dir(), help="output directory (default: <repo>/models)"
        )

    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
