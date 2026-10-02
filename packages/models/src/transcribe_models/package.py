"""Writes and reads model packages (format 2), the distribution format of
`transcribe-model-darwin`. The specification is `docs/spec/model-package.md`.

A package keeps four kinds of files apart, so each can be versioned, cached and downloaded
on its own:

    manifest.json                          entry point: identity, file sizes and SHA-256
    config.json                            architecture hyperparameters, decoding rules
    vocab.<kind>                           vocabulary (e.g. vocab.tiktoken)
    weights.safetensors                    every tensor, once (sharded when large)
    graphs/mlx-<major.minor>/<device>/<graph>.mlxfn
                                           computation graphs without weights

Graphs are exported with the weights as keyword arguments, so they hold no tensors (only
small constants) and depend on the MLX version and device but not on the weight values.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx

FORMAT = 2
DEVICES = ("gpu", "cpu")
# Keeps every file below GitHub's 2 GiB release-asset limit.
MAX_SHARD_BYTES = 2_000_000_000
# Graphs embed constants they capture; a trace bigger than this captured weights.
MAX_GRAPH_BYTES = 1 << 20


@dataclass
class Graph:
    """A function `fn(*args, **weights)` and example positional `args` to trace it with, or
    a list of them to export several traces (e.g. token counts) into one file; an imported
    graph picks the trace matching its arguments' shapes."""

    name: str
    fn: Callable
    args: tuple | list[tuple]


def mlx_series(version: str = mx.__version__) -> str:
    """`0.32.3` -> `0.32`: graphs are compatible within a minor MLX release."""
    return ".".join(version.split(".")[:2])


def file_entry(root: Path, path: Path) -> dict:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(1 << 20):
            digest.update(chunk)
    return {"path": path.relative_to(root).as_posix(), "bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def _shards(weights: dict[str, mx.array], max_bytes: int) -> list[dict[str, mx.array]]:
    shards: list[dict[str, mx.array]] = [{}]
    size = 0
    for key in sorted(weights):
        array = weights[key]
        if shards[-1] and size + array.nbytes > max_bytes:
            shards.append({})
            size = 0
        shards[-1][key] = array
        size += array.nbytes
    return shards


def dtype_name(dtype: mx.Dtype) -> str:
    """`mx.float16` -> `float16`, the spelling of `weights.dtype` in manifests."""
    return str(dtype).removeprefix("mlx.core.")


def _float_dtype(weights: dict[str, mx.array]) -> str:
    dtypes = {dtype_name(a.dtype) for a in weights.values() if mx.issubdtype(a.dtype, mx.floating)}
    if len(dtypes) != 1:
        raise ValueError(f"weights must share one floating-point dtype, got {sorted(dtypes)}")
    return dtypes.pop()


def write(
    out: Path,
    *,
    name: str,
    architecture: str,
    license: str,
    source: str,
    config: dict,
    vocabulary: tuple[str, Path],
    weights: dict[str, mx.array],
    graphs: list[Graph],
    devices: list[str],
    dtype: str | None = None,
    quantization: dict | None = None,
    max_shard_bytes: int = MAX_SHARD_BYTES,
) -> dict:
    """Writes the package to `out` (replaced if present) and returns its manifest.

    `dtype` is the compute dtype of the model's parameters (default: the one floating-point
    dtype all weights share; give it explicitly when some tensors, such as a float32 front
    end, differ). `quantization` is `{bits, group_size, mode}` for quantized weights."""
    if unknown := set(devices) - set(DEVICES):
        raise ValueError(f"unknown devices {unknown}")
    for key in weights:
        if not re.fullmatch(r"[A-Za-z0-9_.\-]+", key):
            raise ValueError(f"weight name {key!r}: use letters, digits, `_`, `.` and `-`")
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    mx.eval(weights)

    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    kind, vocab_source = vocabulary
    vocab_path = out / f"vocab.{kind}"
    shutil.copyfile(vocab_source, vocab_path)

    shards = _shards(weights, max_shard_bytes)
    weight_files = []
    for index, shard in enumerate(shards, 1):
        file = "weights.safetensors" if len(shards) == 1 else f"weights-{index:05d}-of-{len(shards):05d}.safetensors"
        mx.save_safetensors(str(out / file), shard, metadata={"format": "mlx"})
        weight_files.append(file_entry(out, out / file))

    exports = []
    for device in devices:
        mx.set_default_device(mx.gpu if device == "gpu" else mx.cpu)
        directory = out / "graphs" / f"mlx-{mlx_series()}" / device
        directory.mkdir(parents=True)
        files = {}
        for graph in graphs:
            path = directory / f"{graph.name}.mlxfn"
            traces = graph.args if isinstance(graph.args, list) else [graph.args]
            with mx.exporter(str(path), graph.fn) as exporter:
                for args in traces:
                    # `(args, kwargs)`: Python calls take at most 1024 keyword arguments.
                    exporter(args, weights)
            if path.stat().st_size > MAX_GRAPH_BYTES * len(traces):
                raise ValueError(
                    f"{path} is {path.stat().st_size} bytes for {len(traces)} trace(s): the graph captured arrays "
                    "that should be weights"
                )
            files[graph.name] = file_entry(out, path)
        exports.append({"mlx": mx.__version__, "device": device, "files": files})
    mx.set_default_device(mx.gpu)

    manifest = {
        "format": FORMAT,
        "name": name,
        "architecture": architecture,
        "license": license,
        "source": source,
        "config": file_entry(out, out / "config.json"),
        "vocabulary": {"kind": kind, **file_entry(out, vocab_path)},
        "weights": {"dtype": dtype or _float_dtype(weights), "quantization": quantization, "files": weight_files},
        "graphs": exports,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def load_weights(out: Path) -> dict[str, mx.array]:
    manifest = json.loads((out / "manifest.json").read_text())
    weights = {}
    for file in manifest["weights"]["files"]:
        weights.update(mx.load(str(out / file["path"])))
    return weights


def load_graphs(out: Path, device: str, compile: bool = False) -> dict[str, Callable]:
    """The package's graphs for `device`, each bound to the weights: `fn(*args) -> outputs`.

    `compile` fuses kernels like `transcribe_model_darwin` does on the GPU (the weights are
    then constants of the compiled function). Fused kernels round slightly differently, so
    near-ties can flip between compiled and uncompiled graphs."""
    manifest = json.loads((out / "manifest.json").read_text())
    weights = load_weights(out)
    mx.eval(weights)
    export = next(g for g in manifest["graphs"] if g["device"] == device and mlx_series(g["mlx"]) == mlx_series())
    graphs = {}
    for name, file in export["files"].items():
        imported = mx.import_function(str(out / file["path"]))
        # `f(args, kwargs)` rather than `f(*args, **kwargs)`: Python calls take at most 1024
        # keyword arguments, and large-v3 has more weights.
        graph = lambda *args, imported=imported: imported(args, weights)  # noqa: E731
        graphs[name] = mx.compile(graph) if compile else graph
    return graphs
