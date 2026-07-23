#!/usr/bin/env bash
set -euo pipefail

HARNESS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
EVIDENCE_DIR="${HARNESS_ROOT}/serving_native/evidence/19_moe_w13_decode_kernel"
SGLANG_TREE="/home/qinhaiyan/glm52-goal-runs/19-moe_w13_decode_kernel/sglang"
CANDIDATE="${HARNESS_ROOT}/serving_native/candidates/moe_w13_deepgemm_overlay.py"
PYTHON_BIN="${HARNESS_ROOT}/.venv/bin/python"
ABI="${OVERLAY_ABI:-nvfp4}"

case "${ABI}" in
  fp8)
    TASK_BASE="moe_w13_grouped_decode"
    FILE_PREFIX="fp8_clean_overlay"
    BUCKETS=(m16 m32 m16_current_source_m5 m32_current_source_m9)
    SEMANTICS_CONTRACT="both"
    ;;
  nvfp4)
    TASK_BASE="moe_w13_grouped_nvfp4_decode"
    FILE_PREFIX="nvfp4_clean_overlay"
    BUCKETS=(m16 m32)
    SEMANTICS_CONTRACT="plan"
    ;;
  *)
    echo "unsupported OVERLAY_ABI=${ABI}; expected fp8 or nvfp4" >&2
    exit 2
    ;;
esac

export CUDA_VISIBLE_DEVICES=0
export SGLANG_ROOT="${SGLANG_TREE}"
export PYTHONPATH="${SGLANG_TREE}/python:${HARNESS_ROOT}"
export SGLANG_JIT_DEEPGEMM_PRECOMPILE=0
export SGLANG_DG_CACHE_DIR="${EVIDENCE_DIR}/overlay_stock_jit_cache"
export DG_JIT_CACHE_DIR="${SGLANG_DG_CACHE_DIR}"
export SGLANG_GLM52_DEEPGEMM_VARIANT="w13-bm32-a674bcf69"
export SGLANG_GLM52_DEEPGEMM_MANIFEST="${SGLANG_TREE}/third_party/deepgemm_glm52/manifest.json"
export DG_JIT_DEBUG=1
export DG_PRINT_CONFIGS=1
export DG_JIT_PRINT_COMPILER_COMMAND=1
export DG_JIT_PTXAS_VERBOSE=1
export DG_JIT_PTXAS_CHECK=0
export DG_JIT_WITH_LINEINFO=1
export DG_JIT_DUMP_PTX=1
export DG_JIT_DUMP_SASS=1

mkdir -p "${EVIDENCE_DIR}/raw" "${SGLANG_DG_CACHE_DIR}"
nvidia-smi --query-gpu=index,uuid,name,pci.bus_id,clocks.sm,clocks.mem,power.limit \
  --format=csv,noheader > "${EVIDENCE_DIR}/raw/${FILE_PREFIX}_gpu_inventory.csv"

"${PYTHON_BIN}" "${EVIDENCE_DIR}/validate_overlay_semantics.py" \
  --abi "${ABI}" \
  --contract "${SEMANTICS_CONTRACT}" \
  --output "${EVIDENCE_DIR}/raw/${FILE_PREFIX}_semantics.json" \
  > "${EVIDENCE_DIR}/raw/${FILE_PREFIX}_semantics.log" 2>&1

if [[ "${OVERLAY_SEMANTICS_ONLY:-0}" == "1" ]]; then
  exit 0
fi

for bucket in "${BUCKETS[@]}"; do
  task="${TASK_BASE}_${bucket}"
  for trial in 1 2 3; do
    "${HARNESS_ROOT}/serving_native/run.sh" "${task}" \
      --candidate "${CANDIDATE}" \
      --warmup 10 --repeat 100 \
      --output "${EVIDENCE_DIR}/raw/${FILE_PREFIX}_${bucket}_trial${trial}.json" \
      > "${EVIDENCE_DIR}/raw/${FILE_PREFIX}_${bucket}_trial${trial}.log" 2>&1
  done
done
