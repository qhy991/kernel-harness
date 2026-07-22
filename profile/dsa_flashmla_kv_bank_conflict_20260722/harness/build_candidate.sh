#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
SGLANG_ROOT="${SGLANG_ROOT:-$(dirname "${ROOT}")/sglang}"
FLASHMLA_ROOT="${SGLANG_ROOT}/third_party/FlashMLA-goal02"
OUT="${ROOT}/profile/dsa_flashmla_kv_bank_conflict_20260722"
BUILD="${OUT}/build"
PY="${ROOT}/.venv/bin/python"

expected_sglang_base="f93f8867b4bc124c9809c9110ec7361ed11b6b4a"
expected_flashmla_base="05e26647fe840b8baedae486c2d86d5ce4efeb7c"
expected_cutlass="147f5673d0c1c3dcf66f78d677fd647e4a020219"

test "$(git -C "${SGLANG_ROOT}" merge-base HEAD "${expected_sglang_base}")" = "${expected_sglang_base}"
test "$(git -C "${FLASHMLA_ROOT}" rev-parse HEAD^)" = "${expected_flashmla_base}"
test "$(git -C "${FLASHMLA_ROOT}" ls-tree HEAD csrc/cutlass | awk '{print $3}')" = "${expected_cutlass}"
git -C "${SGLANG_ROOT}" diff --check
git -C "${FLASHMLA_ROOT}" diff --check

mkdir -p "${BUILD}" "${OUT}/artifacts" "${OUT}/logs" "${OUT}/source"

"${ROOT}/.venv/bin/cmake" \
  -S "${SGLANG_ROOT}/sgl-kernel" \
  -B "${BUILD}" \
  -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="${ROOT}/.venv/lib/python3.12/site-packages/torch/share/cmake" \
  -DPython_EXECUTABLE="${PY}" \
  -DPython3_EXECUTABLE="${PY}" \
  -DSKBUILD_SABI_COMPONENT=Development.SABIModule \
  -DSKBUILD_SABI_VERSION=3.10 \
  -DFETCHCONTENT_SOURCE_DIR_REPO-FLASHMLA="${FLASHMLA_ROOT}" \
  -DENABLE_BELOW_SM90=OFF \
  -DSGL_KERNEL_ENABLE_FA3=OFF \
  -DSGL_KERNEL_COMPILE_THREADS=4 \
  '-DCMAKE_CXX_FLAGS=-DSGL_FLASHMLA_TORCH_LIBRARY=sgl_kernel_goal02 -DSGL_FLASHMLA_EXTENSION_NAME=flashmla_goal02_ops' \
  >"${OUT}/logs/configure.stdout.txt" \
  2>"${OUT}/logs/configure.stderr.txt"

"${ROOT}/.venv/bin/cmake" --build "${BUILD}" --target flashmla_ops -j 4 \
  >"${OUT}/logs/build.stdout.txt" \
  2>"${OUT}/logs/build.stderr.txt"

cp "${BUILD}/flashmla_ops.abi3.so" "${OUT}/artifacts/flashmla_goal02_ops.so"
git -C "${FLASHMLA_ROOT}" format-patch -1 --output-directory "${OUT}/source" \
  >"${OUT}/logs/format_patch.stdout.txt"
sha256sum "${OUT}/artifacts/flashmla_goal02_ops.so" \
  >"${OUT}/artifacts/flashmla_goal02_ops.so.sha256"

echo "isolated candidate built at ${OUT}/artifacts/flashmla_goal02_ops.so"
