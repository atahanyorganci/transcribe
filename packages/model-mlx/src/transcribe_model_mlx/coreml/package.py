"""Writes and loads Core ML model packages: format 2 packages (`docs/spec/model-package.md`)
whose computation is a set of compiled Core ML models, listed in the manifest's `coreml`
section, instead of MLX weights and graphs.

    manifest.json
    config.json
    vocab.<kind>
    coreml/<model>.mlmodelc/…        compiled models (weights embedded), all files listed

A model may be a multifunction model (one function per input shape, sharing weights).
Each model records the compute units the exporter chose for it (`cpu`, `gpu`, `ane`,
`all`); runtimes may override them.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import coremltools as ct
import numpy as np

from transcribe_model_mlx.package import FORMAT, file_entry

# Stateful models (`MLState`) and multifunction models need macOS 15.
MINIMUM_MACOS = "15.0"
TARGET = ct.target.macOS15
COMPUTE_UNITS = {
    "cpu": ct.ComputeUnit.CPU_ONLY,
    "gpu": ct.ComputeUnit.CPU_AND_GPU,
    "ane": ct.ComputeUnit.CPU_AND_NE,
    "all": ct.ComputeUnit.ALL,
}


@dataclass
class Model:
    """A converted model (`.mlpackage`) to compile into the package."""

    name: str
    package: Path
    compute_units: str
    # Function names of a multifunction model, the default first; empty for one function.
    functions: list[str] = field(default_factory=list)
    # Weight compression, e.g. `int8 per-channel`; None for float16/float32 weights.
    compression: str | None = None


def save_multifunction(packages: dict[str, Path], out: Path) -> Path:
    """Combines single-function `.mlpackage`s into one multifunction `out` (functions named
    by the keys, the first is the default); identical weights are stored once."""
    descriptor = ct.utils.MultiFunctionDescriptor()
    for name, path in packages.items():
        descriptor.add_function(str(path), src_function_name="main", target_function_name=name)
    descriptor.default_function_name = next(iter(packages))
    shutil.rmtree(out, ignore_errors=True)
    ct.utils.save_multifunction(descriptor, str(out))
    return out


def write(
    out: Path,
    *,
    name: str,
    architecture: str,
    license: str,
    source: str,
    config: dict,
    vocabulary: tuple[str, Path],
    models: list[Model],
) -> dict:
    """Writes the package to `out` (replaced if present), compiling every model, and returns
    its manifest."""
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    kind, vocab_source = vocabulary
    vocab_path = out / f"vocab.{kind}"
    shutil.copyfile(vocab_source, vocab_path)
    entries = {}
    for model in models:
        if model.compute_units not in COMPUTE_UNITS:
            raise ValueError(f"{model.name}: unknown compute units {model.compute_units!r}")
        compiled = out / "coreml" / f"{model.name}.mlmodelc"
        compiled.parent.mkdir(exist_ok=True)
        ct.models.utils.compile_model(str(model.package), str(compiled))
        entries[model.name] = {
            "path": compiled.relative_to(out).as_posix(),
            "compute_units": model.compute_units,
            "functions": model.functions,
            "compression": model.compression,
            "files": [file_entry(out, p) for p in sorted(compiled.rglob("*")) if p.is_file()],
        }
    manifest = {
        "format": FORMAT,
        "name": name,
        "architecture": architecture,
        "license": license,
        "source": source,
        "config": file_entry(out, out / "config.json"),
        "vocabulary": {"kind": kind, **file_entry(out, vocab_path)},
        "weights": None,
        "graphs": [],
        "coreml": {"coremltools": ct.__version__, "minimum_macos": MINIMUM_MACOS, "models": entries},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def is_coreml(directory: Path) -> bool:
    manifest = json.loads((Path(directory) / "manifest.json").read_text())
    return bool(manifest.get("coreml"))


def size(directory: Path) -> int:
    """Bytes of every file of the package's Core ML models."""
    manifest = json.loads((Path(directory) / "manifest.json").read_text())
    return sum(f["bytes"] for m in manifest["coreml"]["models"].values() for f in m["files"])


class Runner:
    """A compiled model and its predictions, with every input kept alive.

    coremltools hands NumPy inputs to Core ML without copying them, and Core ML may release
    them after `predict` returns; the release then frees the NumPy array's memory under
    Python's allocator unsafely, and later allocations crash (segmentation faults in NumPy,
    lesson `MODEL-MLX-L-0002`). Holding a reference to every input (inputs are small, bar
    one audio window per encoder call) avoids it."""

    def __init__(self, model: ct.models.CompiledMLModel):
        self.model = model
        self.inputs: list[dict] = []

    def predict(self, inputs: dict, state=None) -> dict:
        self.inputs.append(inputs)
        out = self.model.predict(inputs) if state is None else self.model.predict(inputs, state=state)
        return {name: np.array(value, copy=True) for name, value in out.items()}

    def make_state(self):
        return self.model.make_state()


def load(directory: Path, name: str, function: str | None = None, compute_units: str | None = None) -> Runner:
    """Model `name` of the package (function `function` of a multifunction model), on its
    recorded compute units unless `compute_units` is given."""
    manifest = json.loads((Path(directory) / "manifest.json").read_text())
    entry = manifest["coreml"]["models"][name]
    units = COMPUTE_UNITS[compute_units or entry["compute_units"]]
    return Runner(ct.models.CompiledMLModel(str(Path(directory) / entry["path"]), units, function_name=function))
