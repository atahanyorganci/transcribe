#!/usr/bin/env bash
# Builds the C++ ExecuTorch 1.4.1 static libraries used by `model`'s `engine-executorch`
# feature (the version supported by the `executorch` 0.12 crate) into target/executorch/build,
# which `.cargo/config.toml` exposes as EXECUTORCH_RS_EXECUTORCH_LIB_DIR.
#
# Delegates: XNNPACK, Core ML, MPS; kernels: optimized (+ portable fallbacks).
# Uses Apple's toolchain (/usr/bin), `cmake` from the dev shell and the uv venv's Python
# for ExecuTorch's code generation. Run inside `nix develop`.
set -euo pipefail

repo="$(cd "$(dirname "$0")/../../.." && pwd)"
root="$repo/target/executorch"
python="$repo/packages/model/python/.venv/bin/python"
cmake_bin="$(dirname "$(command -v cmake)")"

mkdir -p "$root"
# ExecuTorch requires the checkout directory to be named `executorch`.
if [[ ! -d $root/executorch ]]; then
  git clone --depth 1 --branch v1.4.1 https://github.com/pytorch/executorch.git "$root/executorch"
  git -C "$root/executorch" submodule update --init --recursive --depth 1 --jobs 8
fi

apple() {
  env -i HOME="$HOME" PATH="$cmake_bin:$(dirname "$python"):/usr/bin:/bin:/usr/sbin:/sbin" TERM=dumb "$@"
}

apple cmake -S "$root/executorch" -B "$root/build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DPYTHON_EXECUTABLE="$python" \
  -DBUILD_TESTING=OFF \
  -DEXECUTORCH_BUILD_XNNPACK=ON \
  -DEXECUTORCH_BUILD_COREML=ON \
  -DEXECUTORCH_BUILD_MPS=ON \
  -DEXECUTORCH_BUILD_KERNELS_OPTIMIZED=ON \
  -DEXECUTORCH_BUILD_EXTENSION_DATA_LOADER=ON \
  -DEXECUTORCH_BUILD_EXTENSION_FLAT_TENSOR=ON \
  -DEXECUTORCH_BUILD_EXTENSION_NAMED_DATA_MAP=ON \
  -DEXECUTORCH_BUILD_EXTENSION_MODULE=ON \
  -DEXECUTORCH_BUILD_EXTENSION_TENSOR=ON \
  -DEXECUTORCH_BUILD_EXECUTOR_RUNNER=OFF \
  -DEXECUTORCH_ENABLE_LOGGING=ON \
  -DEXECUTORCH_ENABLE_PROGRAM_VERIFICATION=ON
apple cmake --build "$root/build" -j "$(sysctl -n hw.ncpu)"
