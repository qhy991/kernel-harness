#!/usr/bin/env bash
set -euo pipefail

KH_ROOT="/home/qinhaiyan/glm52-goal-runs/14-attn_q_b_decode_packed/kernel-harness"
SGLANG_ROOT="/home/qinhaiyan/glm52-goal-runs/14-attn_q_b_decode_packed/sglang"
OUT="${KH_ROOT}/serving_native/evidence/14_attn_q_b_decode_packed/overlay_build_v3"
mkdir -p "${OUT}"
exec > >(tee "${OUT}/build.log") 2>&1

date --iso-8601=seconds
nvidia-smi --query-gpu=index,uuid,name,pci.bus_id --format=csv
git -C "${SGLANG_ROOT}" rev-parse HEAD
sha256sum \
  "${SGLANG_ROOT}/third_party/DeepGEMM-GLM52/csrc/apis/gemm.hpp" \
  "${SGLANG_ROOT}/third_party/DeepGEMM-GLM52/csrc/jit_kernels/impls/sm100_fp8_fp4_gemm_1d1d.hpp" \
  "${SGLANG_ROOT}/third_party/DeepGEMM-GLM52/csrc/tvm_ffi_api.cpp" \
  "${SGLANG_ROOT}/third_party/DeepGEMM-GLM52/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh" \
  "${SGLANG_ROOT}/third_party/DeepGEMM-GLM52/sgl_deep_gemm/__init__.py" \
  > "${OUT}/source_sha256.txt"

export HARNESS_PYTHON="${KH_ROOT}/.venv/bin/python"
export DEEPGEMM_GLM52_COMMIT
DEEPGEMM_GLM52_COMMIT="$(
  tr -d '[:space:]' < "${SGLANG_ROOT}/third_party/DeepGEMM-GLM52/GLM52_OPT_COMMIT.txt"
)"
bash "${SGLANG_ROOT}/third_party/deepgemm_glm52/build_overlay.sh"

cp "${SGLANG_ROOT}/third_party/deepgemm_glm52/manifest.json" \
  "${OUT}/overlay_manifest.json"
cp "$(
  "${KH_ROOT}/.venv/bin/python" -c \
    'import json,sys; print(json.load(open(sys.argv[1]))["provenance"])' \
    "${OUT}/overlay_manifest.json"
)" "${OUT}/overlay_provenance.json"

echo "OVERLAY_BUILD_COMPLETE"
