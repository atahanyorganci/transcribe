#!/usr/bin/env bash
# Build configurations of the `model` crate that are compared against each other.
#
# Cargo features are additive and some are mutually exclusive in effect (e.g. `metal`
# switches every wgpu device to the MSL compiler, `fusion` wraps every CubeCL backend),
# so each configuration gets its own target directory under target/variants/<name>.
#
# Usage: scripts/variants.sh <build|verify|list> [name...]   (run inside `nix develop`)
set -euo pipefail

cd "$(dirname "$0")/../../.."

# SIP drops DYLD_* when this script is started through /usr/bin/env; the prebuilt
# tracel-llvm tools used by `burn-cpu` need it to find zstd (see nix/shell.nix).
export DYLD_FALLBACK_LIBRARY_PATH=${DYLD_FALLBACK_LIBRARY_PATH:-${NIX_DYLD_FALLBACK_LIBRARY_PATH:-}}

PROFILE=${PROFILE:-profiling}

# name -> cargo features (always with --no-default-features)
declare -A FEATURES=(
  [eager]="flex,ndarray,cpu,metal"
  [autotune]="cpu,metal,autotune"
  [fused]="cpu,metal,fusion,autotune"
  [blas]="flex-amx,accelerate"
  # Known bad: WGSL's default (non-autotuned) matmul is wrong for large K; kept to track
  # the upstream bug (repro: examples/op_parity.rs).
  [wgsl]="wgpu"
  [wgsl-autotune]="wgpu,autotune"
  [wgsl-fused]="wgpu,fusion,autotune"
  # Ablation: decomposed attention (MatMul/Softmax) instead of Burn's attention kernel.
  [fused-manual-attn]="cpu,metal,fusion,autotune"
  # Non-Burn engines binding runtimes that execute exported artifacts.
  [engines]="engine-ort,engine-tract,engine-torch,engine-mlx,engine-coreml"
  # Separate binary: ExecuTorch's static XNNPACK/KleidiAI would clash with ONNX Runtime's.
  # Needs scripts/build-executorch.sh first.
  [executorch]="engine-executorch"
)
# Variants importing a non-default ONNX export (relative to packages/model/artifacts/onnx).
declare -A ONNX_DIR=(
  [fused-manual-attn]="tiny.en-manual-attn"
)
ORDER=(eager autotune fused blas wgsl wgsl-autotune wgsl-fused fused-manual-attn engines executorch)

cmd=${1:-list}
shift || true
names=("$@")
[[ ${#names[@]} -eq 0 ]] && names=("${ORDER[@]}")

binary() { echo "target/variants/$1/$PROFILE/$2"; }

build() {
  local name=$1
  echo "==> build $name (${FEATURES[$name]})" >&2
  local onnx=""
  [[ -n ${ONNX_DIR[$name]+x} ]] && onnx="$PWD/packages/model/artifacts/onnx/${ONNX_DIR[$name]}"
  WHISPER_ONNX_DIR=$onnx cargo build --profile "$PROFILE" -p model --bins --no-default-features \
    --features "${FEATURES[$name]}" --target-dir "target/variants/$name"
}

status=0
for name in "${names[@]}"; do
  [[ -n ${FEATURES[$name]+x} ]] || { echo "unknown variant: $name" >&2; exit 2; }
  case $cmd in
    list) echo "$name: ${FEATURES[$name]}" ;;
    build) build "$name" ;;
    verify)
      build "$name"
      echo "==> verify $name" >&2
      if [[ $name == engines || $name == executorch ]]; then
        echo "(non-Burn engines are verified by the correctness gate in \`bench\`)" >&2
      else
        "$(binary "$name" verify)" | grep -v '^{' || status=1
      fi
      ;;
    *) echo "unknown command: $cmd" >&2; exit 2 ;;
  esac
done
exit $status
