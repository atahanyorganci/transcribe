"""Shared paths and small helpers for the `model` package's Python tooling."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any

PACKAGE_DIR = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = PACKAGE_DIR / "artifacts"


def onnx_dir(model: str) -> Path:
    return ARTIFACTS_DIR / "onnx" / model


def fixtures_dir(model: str) -> Path:
    return ARTIFACTS_DIR / "fixtures" / model


def audio_dir() -> Path:
    return ARTIFACTS_DIR / "audio"


def download(url: str, dest: Path) -> Path:
    """Download `url` to `dest` unless it already exists."""
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"downloading {url} -> {dest}")
    with urllib.request.urlopen(url) as response, tmp.open("wb") as file:
        file.write(response.read())
    tmp.rename(dest)
    return dest


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")
