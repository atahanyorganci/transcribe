"""`transcribe-export`: exports checkpoints as model packages.

    transcribe-export whisper base.en large-v3 [--compression pal6|int8|fp16] [--out models]
    transcribe-export parakeet tdt-0.6b-v2 tdt-0.6b-v3 [--compression pal6|int8|fp16]
    transcribe-export nemotron 3.5-asr-0.6b realtime-eou-120m [--compression pal6|int8|fp16]
    transcribe-export cohere transcribe-03-2026 [--compression pal6|int8|fp16]
    transcribe-export references models/<package>...

Architecture modules are imported on demand, so their heavy dependencies (PyTorch,
coremltools, NeMo) only load when used.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from transcribe_models import paths


def _export_whisper(args: argparse.Namespace) -> None:
    from transcribe_models import whisper

    for name in args.models:
        whisper.export(name, args.out, args.compression or "pal6")


def _export_parakeet(args: argparse.Namespace) -> None:
    from transcribe_models import parakeet

    for name in args.models:
        parakeet.export(name, args.out, args.compression or "pal6")


def _export_nemotron(args: argparse.Namespace) -> None:
    from transcribe_models import nemotron

    for name in args.models:
        nemotron.export(name, args.out, args.compression)


def _export_cohere(args: argparse.Namespace) -> None:
    from transcribe_models import cohere

    for name in args.models:
        cohere.export(name, args.out, args.compression or "pal6")


def _write_references(args: argparse.Namespace) -> None:
    import importlib
    import time

    from transcribe_models import manifest as manifests

    modules = {"whisper": "whisper", "parakeet-tdt": "parakeet", "nemotron-rnnt": "nemotron", "cohere-asr": "cohere"}
    for directory in args.packages:
        architecture = manifests.read(directory)["architecture"]
        if architecture not in modules:
            raise SystemExit(f"{directory}: no reference cases for architecture {architecture!r}")
        module = importlib.import_module(f"transcribe_models.{modules[architecture]}")
        start = time.perf_counter()
        module.write_references(directory)
        print(f"{directory.name}: reference.json ({time.perf_counter() - start:.0f} s)", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="transcribe-export", description=__doc__.split("\n")[0])
    architectures = parser.add_subparsers(title="architectures", required=True)

    whisper = architectures.add_parser("whisper", help="OpenAI Whisper checkpoints")
    whisper.add_argument("models", nargs="+", help="checkpoint names, e.g. tiny.en base small medium large-v3-turbo")
    whisper.set_defaults(run=_export_whisper)

    parakeet = architectures.add_parser("parakeet", help="NVIDIA Parakeet TDT checkpoints")
    parakeet.add_argument("models", nargs="+", choices=["tdt-0.6b-v2", "tdt-0.6b-v3"], help="checkpoint names")
    parakeet.set_defaults(run=_export_parakeet)

    nemotron = architectures.add_parser(
        "nemotron", help="NVIDIA's cache-aware RNN-T checkpoints (Nemotron 3.5 ASR, Parakeet realtime EOU)"
    )
    nemotron.add_argument("models", nargs="+", choices=["3.5-asr-0.6b", "realtime-eou-120m"], help="checkpoint names")
    nemotron.set_defaults(run=_export_nemotron)

    cohere = architectures.add_parser("cohere", help="Cohere Transcribe (Hugging Face login and accepted terms)")
    cohere.add_argument("models", nargs="+", choices=["transcribe-03-2026"], help="checkpoint names")
    cohere.set_defaults(run=_export_cohere)

    for subparser in (whisper, parakeet, nemotron, cohere):
        subparser.add_argument(
            "--out", type=Path, default=paths.models_dir(), help="output directory (default: <repo>/models)"
        )
        subparser.add_argument(
            "--compression",
            choices=["pal6", "int8", "fp16"],
            help="weights of Whisper's and Cohere's encoder and decoder, or Parakeet's and Nemotron's encoder: "
            "6-bit k-means palettes, int8 per channel, or float16. The default is pal6 (int8 for Parakeet "
            "realtime EOU); others add a -pal6/-int8/-fp16 suffix and are not covered by the tests",
        )

    references = architectures.add_parser(
        "references", help="rewrite reference.json of exported packages from their models"
    )
    references.add_argument("packages", nargs="+", type=Path, help="package directories")
    references.set_defaults(run=_write_references)

    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
