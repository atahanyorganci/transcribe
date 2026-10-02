"""Reads a model package's `manifest.json` (`docs/spec/model-package.md`), without
importing coremltools: the decoders and the evaluation use it too."""

from __future__ import annotations

import json
from pathlib import Path

# Format of the packages written and read here.
FORMAT = 3


def read(directory: Path) -> dict:
    """The manifest of the package in `directory`; other formats are rejected."""
    path = Path(directory) / "manifest.json"
    manifest = json.loads(path.read_text())
    if manifest.get("format") != FORMAT:
        raise ValueError(
            f"{path}: package format {manifest.get('format')} is not supported (expected {FORMAT}); re-export the model"
        )
    return manifest
