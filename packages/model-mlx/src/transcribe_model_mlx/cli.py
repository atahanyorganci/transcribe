"""`transcribe-export`: exports checkpoints as model packages.

    transcribe-export whisper tiny.en tiny [--device gpu,cpu] [--out models] [--bits 8] [--dtype float16]
    transcribe-export whisper large-v3 --coreml [--compression int8|pal6|fp16]
    transcribe-export parakeet tdt-0.6b-v2 tdt-0.6b-v3 [--out models] [--bits 8] [--dtype float16]
    transcribe-export parakeet tdt-0.6b-v3 --coreml [--compression fp16|int8|pal6]
    transcribe-export references models/<package>...

`--coreml` writes Core ML packages (`transcribe_model_mlx.coreml`) instead of MLX ones.

Architecture modules are imported on demand, so their heavy dependencies (PyTorch for the
references) only load when used.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from transcribe_model_mlx import package, paths


def _export_whisper(args: argparse.Namespace) -> None:
    if args.coreml:
        from transcribe_model_mlx.coreml import whisper as coreml_whisper

        for name in args.models:
            coreml_whisper.export(name, args.out, args.compression or "int8")
        return
    from transcribe_model_mlx.export import whisper

    precision = whisper.Precision(
        dtype=args.dtype or ("float16" if args.bits else "float32"),
        bits=args.bits,
        group_size=args.group_size,
        keep_embedding=args.keep_embedding,
    )
    # Quantized graphs are GPU-only by default: MLX's CPU kernels for quantized matrix
    # products are ~40x slower than float ones on the encoder's 1500-row inputs.
    devices = args.device or (["gpu"] if args.bits else ["gpu", "cpu"])
    for name in args.models:
        whisper.export(name, devices, args.out, precision)


def _export_parakeet(args: argparse.Namespace) -> None:
    if args.coreml:
        from transcribe_model_mlx.coreml import parakeet as coreml_parakeet

        for name in args.models:
            coreml_parakeet.export(name, args.out, args.compression or "fp16")
        return
    from transcribe_model_mlx.export import parakeet

    precision = parakeet.Precision(
        dtype=args.dtype or ("float16" if args.bits else "float32"),
        bits=args.bits,
        group_size=args.group_size,
    )
    for name in args.models:
        parakeet.export(name, args.out, precision)


def _write_references(args: argparse.Namespace) -> None:
    import importlib
    import json
    import time

    modules = {"whisper": "whisper", "parakeet-tdt": "parakeet"}
    for directory in args.packages:
        manifest = json.loads((directory / "manifest.json").read_text())
        architecture = manifest["architecture"]
        if architecture not in modules:
            raise SystemExit(f"{directory}: no reference cases for architecture {architecture!r}")
        kind = "coreml" if manifest.get("coreml") else "export"
        module = importlib.import_module(f"transcribe_model_mlx.{kind}.{modules[architecture]}")
        start = time.perf_counter()
        module.write_references(directory)
        print(f"{directory.name}: reference.json ({time.perf_counter() - start:.0f} s)", flush=True)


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
    whisper.add_argument(
        "--dtype",
        choices=["float32", "float16", "bfloat16"],
        help="compute dtype (default float32, float16 with --bits)",
    )
    whisper.add_argument("--bits", type=int, choices=[4, 8], help="quantize linear layers and the token embedding")
    whisper.add_argument("--group-size", type=int, default=64, choices=[32, 64, 128], help="quantization group size")
    whisper.add_argument("--keep-embedding", action="store_true", help="do not quantize the token embedding")
    whisper.set_defaults(run=_export_whisper)

    whisper.add_argument(
        "--device", type=_devices, help="devices to export graphs for (default gpu,cpu; gpu when quantized)"
    )

    parakeet = architectures.add_parser("parakeet", help="NVIDIA Parakeet TDT checkpoints (GPU graphs only)")
    parakeet.add_argument("models", nargs="+", choices=["tdt-0.6b-v2", "tdt-0.6b-v3"], help="checkpoint names")
    parakeet.add_argument(
        "--dtype",
        choices=["float32", "float16", "bfloat16"],
        help="compute dtype (default float32, float16 with --bits)",
    )
    parakeet.add_argument("--bits", type=int, choices=[4, 8], help="quantize the encoder's linear layers")
    parakeet.add_argument("--group-size", type=int, default=64, choices=[32, 64, 128], help="quantization group size")
    parakeet.set_defaults(run=_export_parakeet)

    for subparser in (whisper, parakeet):
        subparser.add_argument(
            "--out", type=Path, default=paths.models_dir(), help="output directory (default: <repo>/models)"
        )
        subparser.add_argument(
            "--coreml",
            action="store_true",
            help="write a Core ML package (Neural Engine; needs the coreml extra) instead of an MLX one",
        )
        subparser.add_argument(
            "--compression",
            choices=["fp16", "int8", "pal6"],
            help="Core ML weights: float16, int8 per channel, or 6-bit k-means palettes (Whisper: encoder "
            "and decoder, default int8; Parakeet: encoder, default fp16). Names other than the default "
            "get a -<compression> suffix",
        )

    references = architectures.add_parser(
        "references", help="rewrite reference.json of exported packages from their graphs"
    )
    references.add_argument("packages", nargs="+", type=Path, help="package directories")
    references.set_defaults(run=_write_references)

    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
