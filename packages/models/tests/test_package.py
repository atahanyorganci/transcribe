"""The package writer and loader (`transcribe_models.package`) on tiny Core ML models built
here with coremltools' MIL builder, and weight compression."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import coremltools as ct
import numpy as np
import pytest
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types

from transcribe_models import manifest as manifests
from transcribe_models import package, paths

N = 64  # a 64 × 64 weight: above the 2,048 values compression skips
TERMS = package.Terms(license="Apache-2.0", text="Apache-2.0.txt", attribution="Scale by Tests, Apache-2.0.")


def affine(factor: float, out: Path, weight: np.ndarray | None = None) -> Path:
    """`y = x @ W.T * factor` for `x` `[1, N]` float32, saved as an `.mlpackage`; `W` is
    `[N, N]` with 17 distinct values unless `weight` is given."""
    if weight is None:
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
    out = tmp_path / "pkg"
    manifest = package.write(
        out,
        name="scale",
        architecture="scale",
        terms=TERMS,
        source="tests",
        config={"width": N},
        vocabulary=("test", tmp_path / "vocab.txt"),
        models=[
            package.Model("scale", multi, "cpu", list(functions)),
            package.Model("identity", single, "all", compression="test compression"),
        ],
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
        "exporter",
        "config",
        "vocabulary",
        "coremltools",
        "minimum_macos",
        "models",
        "notices",
    }
    assert [n["path"] for n in manifest["notices"]] == ["LICENSE", "NOTICE"]
    assert (out / "LICENSE").read_bytes() == (package.LICENSES / "Apache-2.0.txt").read_bytes()
    notice = (out / "NOTICE").read_text()
    assert notice.startswith("scale\n\nScale by Tests, Apache-2.0.\n\nSource: tests\nLicense: Apache-2.0 (LICENSE)\n")
    assert notice.endswith("- scale: not compressed\n- identity: test compression\n")
    assert manifest["exporter"]["name"] == "transcribe-models"
    assert re.fullmatch(r"[0-9a-f]{40}(-dirty)?", manifest["exporter"]["commit"])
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


def test_writes_weights_files(tmp_path: Path) -> None:
    (tmp_path / "vocab.txt").write_text("hello\n")
    (tmp_path / "decoder.bin").write_bytes(b"\x01\x02\x03")
    out = tmp_path / "pkg"
    manifest = package.write(
        out,
        name="scale",
        architecture="scale",
        terms=TERMS,
        source="tests",
        config={},
        vocabulary=("test", tmp_path / "vocab.txt"),
        models=[package.Model("identity", affine(1.0, tmp_path / "identity.mlpackage"), "cpu")],
        weights=[package.Weights("decoder", "test-int8", tmp_path / "decoder.bin", "test weights")],
    )
    entry = manifest["weights"]["decoder"]
    assert entry["kind"] == "test-int8" and entry["path"] == "weights/decoder.bin" and entry["bytes"] == 3
    assert entry in manifests.files(manifest)
    assert manifests.verify(out) == manifest
    assert (out / "NOTICE").read_text().endswith("- decoder (decoder.bin, read by the runtime): test weights\n")
    models = sum(f["bytes"] for m in manifest["models"].values() for f in m["files"])
    assert package.size(manifest) == models + 3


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
            terms=TERMS,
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
    assert lut.shape == (64,) and lut.dtype == np.float16
    assert indices.shape == (N * N,) and indices.dtype == np.uint8
    assert palettes(weight.copy())[0] is lut  # same contents: cached
    assert len(palettes.cache) == 1
    palettes(weight * 2)
    assert len(palettes.cache) == 2


def test_palettes_are_exact_below_10000_values() -> None:
    """Every tensor is clustered by kmeans1d: exact 1-D k-means over its distinct values,
    weighted by their counts. coremltools picks it itself only from 10,000 float16 values,
    and scikit-learn's threaded k-means below isn't reproducible (MODELS-L-0009)."""
    from coremltools._deps import _kmeans1d

    # Nemotron's depthwise convolutions: 1,024 channels × 9 taps.
    weight = np.random.default_rng(2).standard_normal((1024, 9)).astype(np.float16)
    lut, indices = package.KMeansPalettes(6)(weight)
    values, inverse, counts = np.unique(weight, return_inverse=True, return_counts=True)
    exact = _kmeans1d.cluster(values, 64, weights=counts)
    np.testing.assert_array_equal(lut, np.array(exact.centroids).astype(np.float16))
    np.testing.assert_array_equal(indices, np.array(exact.clusters)[inverse.reshape(-1)])


RANDOM_WEIGHT = np.random.default_rng(3).standard_normal((N, N)).astype(np.float32)


def export(out: Path) -> dict:
    """Writes a package to `out` as an exporter does: a palettized model with a random
    weight (`single`, with coremltools' metadata) and a multifunction model (`multi`)."""
    work = out.with_name(f"{out.name}-work")
    work.mkdir()
    single = package.compress(affine(2.0, work / "s.mlpackage", RANDOM_WEIGHT), work / "s6.mlpackage", "pal6")
    functions = {"double": affine(2.0, work / "d.mlpackage"), "negate": affine(-1.0, work / "n.mlpackage")}
    (work / "vocab.txt").write_text("hello\n")
    return package.write(
        out,
        name="x",
        architecture="x",
        terms=TERMS,
        source="tests",
        config={},
        vocabulary=("test", work / "vocab.txt"),
        models=[
            package.Model("single", single, "cpu", compression=package.COMPRESSION["pal6"]),
            package.Model("multi", package.save_multifunction(functions, work / "m.mlpackage"), "cpu", [*functions]),
        ],
    )


def test_exports_are_reproducible(tmp_path: Path) -> None:
    """Exports in two processes are byte-identical: palettes from kmeans1d, and models
    compiled from canonical specs (MODELS-L-0010). Core ML's compiler writes coremltools'
    metadata (with the conversion date) in random order, and records the SHA-256 of the
    spec, whose serialization varies between processes."""
    script = (
        "import sys, pathlib; sys.path.insert(0, sys.argv[1]); "
        "import test_package as t; t.export(pathlib.Path(sys.argv[2]))"
    )
    for run in ("a", "b"):
        subprocess.run([sys.executable, "-c", script, str(Path(__file__).parent), str(tmp_path / run)], check=True)
    a, b = (manifests.read(tmp_path / run) for run in ("a", "b"))
    assert a == b
    assert b"coremltools" not in (tmp_path / "a" / "coreml" / "single.mlmodelc" / "coremldata.bin").read_bytes()
    x = np.ones((1, N), np.float32)
    y = package.load(tmp_path / "a", "single").predict({"x": x})["y"]
    np.testing.assert_allclose(y, 2 * x @ RANDOM_WEIGHT.T, atol=0.05 * np.abs(y).max())


def test_repo_root(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text('[tool.uv.workspace]\nmembers = ["packages/x"]\n')
    member = tmp_path / "packages" / "x"
    member.mkdir(parents=True)
    (member / "pyproject.toml").write_text('[project]\nname = "x"\n')
    assert paths.repo_root(member) == tmp_path
    assert paths.repo_root(Path(__file__).parent) == Path(__file__).resolve().parents[3]
