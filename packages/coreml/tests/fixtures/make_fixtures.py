"""Writes the compiled Core ML models the `transcribe-coreml` tests load.

    uv run --extra coreml python packages/coreml/tests/fixtures/make_fixtures.py

- `accumulate.mlmodelc`: stateful; `y = 2 * (acc += x)` with `x` `[2, 3]` float32 and the
  state `acc` `[2, 3]` float16; also `n = argmax(x)` (int32).
- `multi.mlmodelc`: multifunction; `double(x) = 2x` (default) and `negate(x) = -x`, `x`
  `[4]` float32.
"""

import shutil
import tempfile
from pathlib import Path

import coremltools as ct
import numpy as np
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types

HERE = Path(__file__).parent
TARGET = ct.target.macOS15


def compile_to(package: str, name: str) -> None:
    out = HERE / name
    shutil.rmtree(out, ignore_errors=True)
    ct.models.utils.compile_model(package, str(out))


def accumulate() -> None:
    @mb.program(
        input_specs=[
            mb.TensorSpec((2, 3), dtype=types.fp32),
            mb.StateTensorSpec((2, 3), dtype=types.fp16),
        ],
        opset_version=ct.target.iOS18,
    )
    def prog(x, acc):
        total = mb.add(x=mb.read_state(input=acc), y=mb.cast(x=x, dtype="fp16"))
        mb.coreml_update_state(state=acc, value=total)
        y = mb.cast(x=mb.mul(x=total, y=np.float16(2.0)), dtype="fp32", name="y")
        n = mb.reduce_argmax(x=mb.reshape(x=x, shape=[6]), axis=0, keep_dims=True, name="n")
        return y, n

    model = ct.convert(prog, minimum_deployment_target=TARGET, compute_precision=ct.precision.FLOAT32)
    with tempfile.TemporaryDirectory() as tmp:
        model.save(f"{tmp}/accumulate.mlpackage")
        compile_to(f"{tmp}/accumulate.mlpackage", "accumulate.mlmodelc")


def scale(factor: float):
    @mb.program(input_specs=[mb.TensorSpec((4,), dtype=types.fp32)], opset_version=ct.target.iOS18)
    def prog(x):
        return mb.mul(x=x, y=np.float32(factor), name="y")

    return prog


def multi() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        paths = {}
        for name, factor in (("double", 2.0), ("negate", -1.0)):
            model = ct.convert(scale(factor), minimum_deployment_target=TARGET, compute_precision=ct.precision.FLOAT32)
            paths[name] = f"{tmp}/{name}.mlpackage"
            model.save(paths[name])
        descriptor = ct.utils.MultiFunctionDescriptor()
        for name, path in paths.items():
            descriptor.add_function(path, src_function_name="main", target_function_name=name)
        descriptor.default_function_name = "double"
        ct.utils.save_multifunction(descriptor, f"{tmp}/multi.mlpackage")
        compile_to(f"{tmp}/multi.mlpackage", "multi.mlmodelc")


if __name__ == "__main__":
    accumulate()
    multi()
    for path in sorted(HERE.glob("*.mlmodelc")):
        print(path.name, sum(f.stat().st_size for f in path.rglob("*") if f.is_file()), "bytes")
