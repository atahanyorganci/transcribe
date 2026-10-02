"""Repository paths shared with the Rust side: exported packages and test audio live at the
root (`models/`, `testdata/`), both gitignored."""

from __future__ import annotations

import tomllib
from pathlib import Path


def repo_root(start: Path | None = None) -> Path:
    """The nearest directory (from `start`, default the working directory) whose
    `pyproject.toml` declares the uv workspace; `start` itself if there is none."""
    start = (start or Path.cwd()).resolve()
    for directory in (start, *start.parents):
        pyproject = directory / "pyproject.toml"
        if pyproject.is_file() and "workspace" in tomllib.loads(pyproject.read_text()).get("tool", {}).get("uv", {}):
            return directory
    return start


def models_dir() -> Path:
    return repo_root() / "models"
