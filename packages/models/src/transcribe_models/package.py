"""Writes and loads model packages (`docs/spec/model-package.md`): a manifest, the
architecture's config and vocabulary, and compiled Core ML models listed with every file.

    manifest.json
    config.json
    vocab.<kind>
    coreml/<model>.mlmodelc/…        compiled models (weights embedded), all files listed

A model may be a multifunction model (one function per input shape, sharing weights).
Each model records the compute units the exporter chose for it (`cpu`, `gpu`, `ane`,
`all`); runtimes may override them.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import coremltools as ct
import coremltools.optimize.coreml as cto
import numpy as np

from transcribe_models import manifest as manifests
from transcribe_models.manifest import FORMAT


def file_entry(root: Path, path: Path) -> dict:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(1 << 20):
            digest.update(chunk)
    return {"path": path.relative_to(root).as_posix(), "bytes": path.stat().st_size, "sha256": digest.hexdigest()}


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


# Weight compression of a converted model: name -> description recorded in the manifest.
# The encoders are compute-bound on the Neural Engine, so compression shrinks them without
# changing their speed; a Whisper decoder step reads all its weights, so it gets faster.
COMPRESSION = {
    "fp16": None,
    "int8": "int8 linear symmetric per output channel",
    "pal6": "6-bit k-means palettes per tensor",
}


class KMeansPalettes:
    """`lut_function` for coremltools' custom palettization: exact 1-D k-means (kmeans1d,
    vendored in coremltools) over the tensor's distinct values weighted by their counts, for
    every tensor. `mode="kmeans"` uses kmeans1d only from 10,000 float16 values and
    scikit-learn's threaded k-means below, whose palettes differ from run to run
    (MODELS-L-0009). Cached by tensor contents, so the functions of a multifunction model,
    which share their weights, are clustered once (coremltools can't palettize a
    multifunction model)."""

    def __init__(self, nbits: int):
        self.nbits = nbits
        self.cache: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}

    def __call__(self, weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        from coremltools.models.neural_network.quantization_utils import _get_kmeans_lookup_table_and_weight

        key = (weight.dtype.str, weight.shape, hashlib.sha256(weight.tobytes()).digest())
        if key not in self.cache:
            lut, indices = _get_kmeans_lookup_table_and_weight(self.nbits, weight, force_kmeans1d=True)
            self.cache[key] = (lut.astype(weight.dtype), indices.astype(np.uint8))
        return self.cache[key]


def compress(package: Path, out: Path, compression: str, palettes: KMeansPalettes | None = None) -> Path:
    """`package` with its weights compressed (`COMPRESSION`), saved to `out` (and `package`
    deleted); `package` itself for `fp16`. Weights of fewer than 2,048 values (norms, biases)
    stay float16. Pass one `palettes` to every function of a multifunction model."""
    if compression not in COMPRESSION:
        raise ValueError(f"unknown compression {compression!r} (choose from {sorted(COMPRESSION)})")
    if compression == "fp16":
        return package
    model = ct.models.MLModel(str(package), skip_model_load=True)
    if compression == "int8":
        config = cto.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8", granularity="per_channel")
        compressed = cto.linear_quantize_weights(model, cto.OptimizationConfig(global_config=config))
    else:
        config = cto.OpPalettizerConfig(
            mode="custom", lut_function=palettes or KMeansPalettes(6), granularity="per_tensor"
        )
        compressed = cto.palettize_weights(model, cto.OptimizationConfig(global_config=config))
    compressed.save(str(out))
    shutil.rmtree(package)  # large models: keep only one copy on disk
    return out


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


def canonicalize(package: Path) -> None:
    """Rewrites the spec of the converted model `package` in place, so that compiling it
    gives the same bytes on every export (MODELS-L-0010): without user-defined metadata
    (`ct.convert` records the coremltools and source versions and the conversion date there,
    and Core ML's compiler writes the entries in random order), and with map entries sorted
    (their serialized order varies from process to process, and the compiled model records
    the spec's SHA-256 in `analytics/coremldata.bin`). The manifest records the coremltools
    version."""
    from coremltools.libmodelpackage import ModelPackage

    path = Path(ModelPackage(str(package)).getRootModel().path())
    spec = ct.proto.Model_pb2.Model()
    spec.ParseFromString(path.read_bytes())
    spec.description.metadata.userDefined.clear()
    path.write_bytes(spec.SerializeToString(deterministic=True))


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
    notices: list[Path] = (),
) -> dict:
    """Writes the package to `out` (replaced if present), compiling every model from a
    canonical spec (`canonicalize`, which changes the converted models in place), and
    returns its manifest. `notices` (e.g. a license whose terms require a copy with the
    weights) are copied to the package root and listed."""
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
        canonicalize(model.package)
        ct.models.utils.compile_model(str(model.package), str(compiled))
        entries[model.name] = {
            "path": compiled.relative_to(out).as_posix(),
            "compute_units": model.compute_units,
            "functions": model.functions,
            "compression": model.compression,
            "files": [file_entry(out, p) for p in sorted(compiled.rglob("*")) if p.is_file()],
        }
    notice_entries = []
    for notice in notices:
        shutil.copyfile(notice, out / notice.name)
        notice_entries.append(file_entry(out, out / notice.name))
    manifest = {
        "format": FORMAT,
        "name": name,
        "architecture": architecture,
        "license": license,
        "source": source,
        "config": file_entry(out, out / "config.json"),
        "vocabulary": {"kind": kind, **file_entry(out, vocab_path)},
        "coremltools": ct.__version__,
        "minimum_macos": MINIMUM_MACOS,
        "models": entries,
    }
    if notice_entries:
        manifest["notices"] = notice_entries
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def size(manifest: dict) -> int:
    """Bytes of every file of a package's models."""
    return sum(f["bytes"] for m in manifest["models"].values() for f in m["files"])


class Runner:
    """A compiled model and its predictions, with every input kept alive.

    coremltools hands NumPy inputs to Core ML without copying them, and Core ML may release
    them after `predict` returns; the release then frees the NumPy array's memory under
    Python's allocator unsafely, and later allocations crash (segmentation faults in NumPy,
    lesson `MODELS-L-0002`). Holding a reference to every input (inputs are small, bar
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
    entry = manifests.read(directory)["models"][name]
    units = COMPUTE_UNITS[compute_units or entry["compute_units"]]
    return Runner(ct.models.CompiledMLModel(str(Path(directory) / entry["path"]), units, function_name=function))
