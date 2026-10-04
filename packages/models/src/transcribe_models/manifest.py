"""Reads a model package's `manifest.json` (`docs/spec/model-package.md`), without
importing coremltools: the decoders, the evaluation and the publisher use it too."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath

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


def files(manifest: dict) -> list[dict]:
    """Every file entry of a package (`path`, `bytes`, `sha256`): config, vocabulary, the
    models' files, the weights files and the notices; `manifest.json` itself is not one."""
    entries = [manifest["config"], manifest["vocabulary"]]
    for model in manifest["models"].values():
        entries += model["files"]
    entries += list(manifest.get("weights", {}).values())
    return entries + manifest.get("notices", [])


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        while chunk := file.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def verify(directory: Path) -> dict:
    """The manifest of the package in `directory` after checking every file it lists: a
    relative path of normal components, listed once, with the recorded size and SHA-256
    (what `Package::verify` checks in Rust). Raises `ValueError` naming the first problem."""
    directory = Path(directory)
    manifest = read(directory)
    seen = set()
    for entry in files(manifest):
        path = entry["path"]
        parts = PurePosixPath(path).parts
        if not parts or path.startswith("/") or "\\" in path or any(p in (".", "..") for p in parts):
            raise ValueError(f"{directory}: invalid path {path!r}")
        if path in seen or path == "manifest.json":
            raise ValueError(f"{directory}: {path} is listed twice or names the manifest")
        seen.add(path)
        file = directory / path
        if not file.is_file():
            raise ValueError(f"{directory}: {path} is missing")
        if file.stat().st_size != entry["bytes"]:
            raise ValueError(f"{directory}: {path} has {file.stat().st_size} bytes, the manifest {entry['bytes']}")
        if sha256(file) != entry["sha256"]:
            raise ValueError(f"{directory}: {path} doesn't match its SHA-256")
    return manifest
