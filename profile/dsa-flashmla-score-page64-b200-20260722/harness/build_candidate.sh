#!/usr/bin/env bash
set -euo pipefail

# CPU-only build phase. Do not invoke this script through a GPU lease wrapper.
KH_ROOT=/home/qinhaiyan/glm52-goal-runs/04-dsa_decode_score_path/kernel-harness
SGLANG_ROOT_ISOLATED=/home/qinhaiyan/glm52-goal-runs/04-dsa_decode_score_path/sglang
RUN_DIR="$KH_ROOT/profile/dsa-flashmla-score-page64-b200-20260722"
BUILD_DIR="${GOAL04_BUILD_DIR:-$RUN_DIR/build}"
BUILD_ID="${GOAL04_BUILD_ID:-bsymbolic-001}"
BUILD_RECORD="$RUN_DIR/builds/$BUILD_ID"
ARTIFACT="${GOAL04_ARTIFACT:-$RUN_DIR/artifacts/flashmla_goal04_page64_ops.so}"
PY="$KH_ROOT/.venv/bin/python"
SGL_KERNEL_ROOT="$SGLANG_ROOT_ISOLATED/sgl-kernel"
FLASHMLA_ROOT="$SGLANG_ROOT_ISOLATED/third_party/FlashMLA-goal04"
SOURCE_COMMIT=5fa2b1f63aa74a72f2db0e3797ee0ffa867d38cd

if [[ ! "$BUILD_ID" =~ ^[a-z0-9][a-z0-9._-]*$ ]]; then
  echo "invalid GOAL04_BUILD_ID: $BUILD_ID" >&2
  exit 64
fi
if [[ -e "$BUILD_RECORD/build.complete" || -e "$BUILD_RECORD/cmake_configure.stdout.txt" ]]; then
  echo "refusing to overwrite build record: $BUILD_RECORD" >&2
  exit 64
fi
if [[ -e "$ARTIFACT" ]]; then
  echo "refusing to overwrite candidate artifact: $ARTIFACT" >&2
  exit 64
fi
if [[ ! -d "$FLASHMLA_ROOT/.git" ]]; then
  echo "FlashMLA source checkout is missing; run harness/prepare_source.sh CPU-only first" >&2
  exit 64
fi
if [[ "$(git -C "$FLASHMLA_ROOT" rev-parse HEAD)" != "$SOURCE_COMMIT" ]]; then
  echo "FlashMLA source commit mismatch" >&2
  exit 64
fi

mkdir -p "$BUILD_RECORD" "$(dirname "$ARTIFACT")" "$RUN_DIR/source"
"$KH_ROOT/.venv/bin/cmake" \
  -S "$SGL_KERNEL_ROOT" \
  -B "$BUILD_DIR" \
  -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$KH_ROOT/.venv/lib/python3.12/site-packages/torch/share/cmake" \
  -DPython_EXECUTABLE="$PY" \
  -DPython3_EXECUTABLE="$PY" \
  -DSKBUILD_SABI_COMPONENT=Development.SABIModule \
  -DSKBUILD_SABI_VERSION=3.10 \
  -DFETCHCONTENT_SOURCE_DIR_REPO-FLASHMLA="$FLASHMLA_ROOT" \
  -DENABLE_BELOW_SM90=OFF \
  -DSGL_KERNEL_ENABLE_FA3=OFF \
  -DSGL_KERNEL_COMPILE_THREADS=4 \
  "-DCMAKE_MODULE_LINKER_FLAGS=-Wl,-Bsymbolic" \
  "-DCMAKE_CUDA_FLAGS=-lineinfo -Xptxas=-v" \
  '-DCMAKE_CXX_FLAGS=-DSGL_FLASHMLA_TORCH_LIBRARY=sgl_kernel_goal04_page64 -DSGL_FLASHMLA_EXTENSION_NAME=flashmla_goal04_page64_ops' \
  > "$BUILD_RECORD/cmake_configure.stdout.txt" \
  2> "$BUILD_RECORD/cmake_configure.stderr.txt"
"$KH_ROOT/.venv/bin/cmake" --build "$BUILD_DIR" --target flashmla_ops -j 4 \
  > "$BUILD_RECORD/cmake_build.stdout.txt" \
  2> "$BUILD_RECORD/cmake_build.stderr.txt"
cp "$BUILD_DIR/flashmla_ops.abi3.so" "$ARTIFACT"

sha256sum "$ARTIFACT" > "$BUILD_RECORD/candidate_artifact.sha256"
readelf -dW "$ARTIFACT" > "$BUILD_RECORD/candidate_elf_dynamic.txt"
readelf -rW "$ARTIFACT" > "$BUILD_RECORD/candidate_elf_relocations.txt"
if ! grep -q 'SYMBOLIC' "$BUILD_RECORD/candidate_elf_dynamic.txt"; then
  echo "candidate DSO is not locally bound" >&2
  exit 64
fi
if grep -q 'run_flash_splitkv_mla_fp8_sparse_kernel' \
  "$BUILD_RECORD/candidate_elf_relocations.txt"; then
  echo "candidate sparse-kernel launcher remains dynamically preemptable" >&2
  exit 64
fi
cuobjdump --dump-resource-usage "$ARTIFACT" \
  > "$BUILD_RECORD/candidate_resource_usage.txt"
git -C "$FLASHMLA_ROOT" format-patch -1 --stdout \
  > "$RUN_DIR/source/0001-page64-flattened-coordinate.patch"
touch "$BUILD_RECORD/build.complete"
