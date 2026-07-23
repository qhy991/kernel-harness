#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 stock|bm32|bm64|bm96|bm128" >&2
  exit 64
fi

MODE="$1"
HARNESS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
EVIDENCE_DIR="${HARNESS_ROOT}/serving_native/evidence/19_moe_w13_decode_kernel"
SGLANG_TREE="/home/qinhaiyan/glm52-goal-runs/19-moe_w13_decode_kernel/sglang"
PROFILE="${EVIDENCE_DIR}/profile_w13_once.py"
CANDIDATE="${HARNESS_ROOT}/serving_native/candidates/moe_w13_deepgemm_policy.py"
PYTHON_BIN="${HARNESS_ROOT}/.venv/bin/python"

export CUDA_VISIBLE_DEVICES=0
export SGLANG_ROOT="${SGLANG_TREE}"
export PYTHONPATH="${SGLANG_TREE}/python:${HARNESS_ROOT}"
export SGLANG_JIT_DEEPGEMM_PRECOMPILE=0
export SGLANG_DG_CACHE_DIR="${EVIDENCE_DIR}/nsys_jit_cache"
export DG_JIT_DEBUG=0
export DG_PRINT_CONFIGS=1
export DG_JIT_PTXAS_VERBOSE=0
export DG_JIT_WITH_LINEINFO=1

candidate_args=()
case "${MODE}" in
  stock)
    ;;
  bm32|bm64|bm96|bm128)
    export GLM52_W13_BLOCK_M="${MODE#bm}"
    export GLM52_W13_NUM_SMS=148
    export GLM52_W13_PDL=0
    candidate_args=(--candidate "${CANDIDATE}")
    ;;
  *)
    echo "unsupported mode: ${MODE}" >&2
    exit 64
    ;;
esac

mkdir -p "${EVIDENCE_DIR}/raw" "${SGLANG_DG_CACHE_DIR}"
for bucket in m16 m32; do
  task="moe_w13_grouped_nvfp4_decode_${bucket}"
  stem="nsys_${MODE}_${bucket}"
  nsys profile \
    --trace=cuda,nvtx,osrt \
    --capture-range=nvtx \
    --nvtx-capture=glm52_w13_profile \
    --capture-range-end=stop \
    --sample=none \
    --cpuctxsw=none \
    --force-overwrite=true \
    --output="${EVIDENCE_DIR}/raw/${stem}" \
    "${PYTHON_BIN}" "${PROFILE}" "${task}" \
    "${candidate_args[@]}" \
    --output "${EVIDENCE_DIR}/raw/${stem}_launch.json" \
    > "${EVIDENCE_DIR}/raw/${stem}.log" 2>&1
  nsys stats \
    --report cuda_gpu_kern_sum,cuda_api_sum \
    --format csv \
    "${EVIDENCE_DIR}/raw/${stem}.nsys-rep" \
    > "${EVIDENCE_DIR}/raw/${stem}_stats.csv"
done
