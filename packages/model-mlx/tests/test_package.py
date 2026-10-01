"""The package writer and reader on small synthetic packages."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import mlx.core as mx
import pytest

from transcribe_model_mlx import package, paths


def affine(x, **weights):
    return (x * weights["w.scale"] + weights["w.shift"],)


@pytest.fixture
def weights() -> dict[str, mx.array]:
    return {"w.scale": mx.array([2.0, 2.0, 2.0]), "w.shift": mx.array([1.0, 0.0, -1.0])}


def write(out: Path, weights: dict, **overrides) -> dict:
    vocab = out.parent / "vocab.txt"
    vocab.write_text("hello")
    kwargs = {
        "name": "affine",
        "architecture": "affine",
        "license": "Apache-2.0",
        "source": "tests",
        "config": {"width": 3},
        "vocabulary": ("test", vocab),
        "weights": weights,
        "graphs": [package.Graph("affine", affine, (mx.zeros((3,)),))],
        "devices": ["gpu", "cpu"],
    }
    return package.write(out, **(kwargs | overrides))


def test_writes_a_package_that_loads(tmp_path: Path, weights: dict) -> None:
    out = tmp_path / "affine"
    manifest = write(out, weights)

    assert manifest == json.loads((out / "manifest.json").read_text())
    assert manifest["format"] == package.FORMAT == 2
    assert json.loads((out / "config.json").read_text()) == {"width": 3}
    assert manifest["vocabulary"]["kind"] == "test"
    assert (out / manifest["vocabulary"]["path"]).read_text() == "hello"
    assert manifest["weights"] | {"files": None} == {"dtype": "float32", "quantization": None, "files": None}

    series = package.mlx_series()
    assert [(g["device"], g["mlx"]) for g in manifest["graphs"]] == [("gpu", mx.__version__), ("cpu", mx.__version__)]
    assert manifest["graphs"][0]["files"]["affine"]["path"] == f"graphs/mlx-{series}/gpu/affine.mlxfn"

    entries = [manifest["config"], manifest["vocabulary"], *manifest["weights"]["files"]]
    entries += [file for g in manifest["graphs"] for file in g["files"].values()]
    for entry in entries:
        data = (out / entry["path"]).read_bytes()
        assert entry["bytes"] == len(data)
        assert entry["sha256"] == hashlib.sha256(data).hexdigest()

    assert package.load_weights(out).keys() == weights.keys()
    for device in ("gpu", "cpu"):
        (y,) = package.load_graphs(out, device)["affine"](mx.array([1.0, 2.0, 3.0]))
        assert y.tolist() == [3.0, 4.0, 5.0]


def test_graphs_hold_no_weights(tmp_path: Path) -> None:
    big = {"w.scale": mx.ones((512, 512)), "w.shift": mx.zeros((512,))}
    manifest = write(tmp_path / "affine", big, graphs=[package.Graph("affine", affine, (mx.zeros((512,)),))])
    graph = manifest["graphs"][0]["files"]["affine"]
    weights = manifest["weights"]["files"][0]
    assert graph["bytes"] < 16 * 1024 < weights["bytes"]

    # 2 MiB of data captured by the graph instead of passed as a weight. Evaluated: an
    # unevaluated array is exported as the operations producing it.
    captured = mx.ones((512, 1024))
    mx.eval(captured)

    def leaky(x, **weights):
        return (x @ captured,)

    with pytest.raises(ValueError, match="should be weights"):
        write(tmp_path / "leaky", big, graphs=[package.Graph("leaky", leaky, (mx.zeros((512,)),))])


def test_more_than_1024_weights(tmp_path: Path) -> None:
    weights = {f"w.{i}": mx.array([float(i)]) for i in range(1100)}

    def total(x, **weights):
        return (x + sum(weights.values()),)

    out = tmp_path / "many"
    write(out, weights, graphs=[package.Graph("total", total, (mx.zeros((1,)),))], devices=["gpu"])
    (y,) = package.load_graphs(out, "gpu")["total"](mx.array([1.0]))
    assert y.item() == 1 + sum(range(1100))


def test_shards_large_weights(tmp_path: Path) -> None:
    weights = {f"layer.{i}.weight": mx.full((256,), float(i)) for i in range(4)}  # 1 KiB each
    out = tmp_path / "sharded"
    manifest = write(out, weights, graphs=[], max_shard_bytes=2048)
    files = [f["path"] for f in manifest["weights"]["files"]]
    assert files == [f"weights-0000{i}-of-00002.safetensors" for i in (1, 2)]
    loaded = package.load_weights(out)
    assert sorted(loaded) == sorted(weights)
    assert loaded["layer.3.weight"].tolist() == [3.0] * 256


def test_rejects_invalid_inputs(tmp_path: Path, weights: dict) -> None:
    with pytest.raises(ValueError, match="weight name"):
        write(tmp_path / "a", {"bad name": mx.zeros((1,))}, graphs=[])
    with pytest.raises(ValueError, match="unknown devices"):
        write(tmp_path / "b", weights, devices=["ane"])
    with pytest.raises(ValueError, match="one floating-point dtype"):
        write(tmp_path / "c", {"a": mx.zeros((1,)), "b": mx.zeros((1,), dtype=mx.float16)}, graphs=[])


def test_mlx_series() -> None:
    assert package.mlx_series("0.32.3") == "0.32"
    assert package.mlx_series("1.0") == "1.0"


def test_repo_root(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text('[tool.uv.workspace]\nmembers = ["packages/x"]\n')
    member = tmp_path / "packages" / "x"
    member.mkdir(parents=True)
    (member / "pyproject.toml").write_text('[project]\nname = "x"\n')
    assert paths.repo_root(member) == tmp_path
    assert paths.repo_root(Path(__file__).parent) == Path(__file__).resolve().parents[3]
