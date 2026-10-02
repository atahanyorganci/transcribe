"""The package writer and loader (`transcribe_models.package`) on tiny Core ML models built
here with coremltools' MIL builder, and weight compression."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import coremltools as ct
import numpy as np
import pytest
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types

from transcribe_models import manifest as manifests
from transcribe_models import package, paths

N = 64  # a 64 × 64 weight: above the 2,048 values compression skips


def affine(factor: float, out: Path) -> Path:
    """`y = x @ W.T * factor` for `x` `[1, N]` float32, saved as an `.mlpackage`."""
    weight = (np.arange(N * N, dtype=np.float32).reshape(N, N) % 17 - 8) / 8

    @mb.program(input_specs=[mb.TensorSpec((1, N), dtype=types.fp32)], opset_version=ct.target.iOS18)
    def prog(x):
        return mb.mul(x=mb.linear(x=x, weight=weight), y=np.float32(factor), name="y")

    model = ct.convert(prog, minimum_deployment_target=package.TARGET, compute_precision=ct.precision.FLOAT16)
    model.save(str(out))
    return out


@pytest.fixture
def written(tmp_path: Path) -> tuple[Path, dict]:
    functions = {"double": affine(2.0, tmp_path / "double.mlpackage"), "negate": affine(-1.0, tmp_path / "n.mlpackage")}
    multi = package.save_multifunction(functions, tmp_path / "scale.mlpackage")
    single = affine(1.0, tmp_path / "identity.mlpackage")
    (tmp_path / "vocab.txt").write_text("hello\n")
    (tmp_path / "LICENSE").write_text("terms\n")
    out = tmp_path / "pkg"
    manifest = package.write(
        out,
        name="scale",
        architecture="scale",
        license="Apache-2.0",
        source="tests",
        config={"width": N},
        vocabulary=("test", tmp_path / "vocab.txt"),
        models=[
            package.Model("scale", multi, "cpu", list(functions)),
            package.Model("identity", single, "all", compression="test compression"),
        ],
        notices=[tmp_path / "LICENSE"],
    )
    return out, manifest


def test_writes_a_package_that_loads(written: tuple[Path, dict]) -> None:
    out, manifest = written
    assert manifest == json.loads((out / "manifest.json").read_text())
    assert manifest["format"] == package.FORMAT == 3
    assert set(manifest) == {
        "format",
        "name",
        "architecture",
        "license",
        "source",
        "config",
        "vocabulary",
        "coremltools",
        "minimum_macos",
        "models",
        "notices",
    }
    assert [n["path"] for n in manifest["notices"]] == ["LICENSE"]
    assert (out / "LICENSE").read_text() == "terms\n"
    assert manifests.read(out) == manifest
    assert json.loads((out / "config.json").read_text()) == {"width": N}
    models = manifest["models"]
    assert models["scale"]["functions"] == ["double", "negate"]
    assert models["scale"]["compute_units"] == "cpu"
    assert models["identity"]["compression"] == "test compression"
    for model in models.values():
        assert model["files"], model
        for file in model["files"]:
            path = out / file["path"]
            assert file["path"].startswith(model["path"] + "/")
            assert path.stat().st_size == file["bytes"]
            assert hashlib.sha256(path.read_bytes()).hexdigest() == file["sha256"]
    x = np.ones((1, N), np.float32)
    double = package.load(out, "scale", "double").predict({"x": x})["y"]
    negate = package.load(out, "scale", "negate", compute_units="cpu").predict({"x": x})["y"]
    np.testing.assert_allclose(double, -2 * negate, rtol=1e-3)
    assert package.size(manifest) == sum(f["bytes"] for m in models.values() for f in m["files"])


def test_rejects_other_formats(written: tuple[Path, dict]) -> None:
    out, manifest = written
    (out / "manifest.json").write_text(json.dumps({**manifest, "format": 2}))
    with pytest.raises(ValueError, match="re-export"):
        manifests.read(out)
    with pytest.raises(ValueError, match="re-export"):
        package.load(out, "identity")


def test_runner_keeps_inputs_and_copies_outputs(written: tuple[Path, dict]) -> None:
    out, _ = written
    runner = package.load(out, "identity")
    first = runner.predict({"x": np.ones((1, N), np.float32)})["y"]
    runner.predict({"x": np.zeros((1, N), np.float32)})
    assert len(runner.inputs) == 2 and first.flags["OWNDATA"]
    assert np.abs(first).sum() > 0


def test_rejects_unknown_compute_units(tmp_path: Path) -> None:
    (tmp_path / "vocab.txt").write_text("")
    with pytest.raises(ValueError, match="compute units"):
        package.write(
            tmp_path / "pkg",
            name="x",
            architecture="x",
            license="MIT",
            source="tests",
            config={},
            vocabulary=("test", tmp_path / "vocab.txt"),
            models=[package.Model("m", affine(1.0, tmp_path / "m.mlpackage"), "npu")],
        )


@pytest.mark.parametrize("compression", ["int8", "pal6"])
def test_compression_keeps_the_function_close(tmp_path: Path, compression: str) -> None:
    x = np.random.default_rng(0).standard_normal((1, N)).astype(np.float32)
    reference = ct.models.MLModel(str(affine(2.0, tmp_path / "ref.mlpackage"))).predict({"x": x})["y"]
    source = affine(2.0, tmp_path / "src.mlpackage")
    compressed = package.compress(source, tmp_path / "out.mlpackage", compression)
    assert not source.exists(), "the uncompressed copy is deleted"
    y = ct.models.MLModel(str(compressed)).predict({"x": x})["y"]
    # The weight has 17 distinct values, so both compressions represent it almost exactly.
    np.testing.assert_allclose(y, reference, atol=0.05 * np.abs(reference).max())
    assert package.compress(compressed, tmp_path / "unused", "fp16") == compressed
    with pytest.raises(ValueError, match="compression"):
        package.compress(compressed, tmp_path / "x", "int4")


def test_palettes_are_clustered_once_per_weight() -> None:
    palettes = package.KMeansPalettes(6)
    weight = np.random.default_rng(1).standard_normal((N, N)).astype(np.float16)
    lut, indices = palettes(weight)
    # Below 10,000 values coremltools clusters with scikit-learn, which returns [64, 1].
    assert lut.shape[0] == 64 and lut.dtype == np.float16 and indices.dtype == np.uint8
    assert palettes(weight.copy())[0] is lut  # same contents: cached
    assert len(palettes.cache) == 1
    palettes(weight * 2)
    assert len(palettes.cache) == 2


def test_repo_root(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text('[tool.uv.workspace]\nmembers = ["packages/x"]\n')
    member = tmp_path / "packages" / "x"
    member.mkdir(parents=True)
    (member / "pyproject.toml").write_text('[project]\nname = "x"\n')
    assert paths.repo_root(member) == tmp_path
    assert paths.repo_root(Path(__file__).parent) == Path(__file__).resolve().parents[3]
