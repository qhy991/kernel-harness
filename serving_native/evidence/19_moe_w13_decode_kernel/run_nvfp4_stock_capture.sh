#!/usr/bin/env bash
set -euo pipefail

HARNESS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
EVIDENCE_DIR="${HARNESS_ROOT}/serving_native/evidence/19_moe_w13_decode_kernel"
SGLANG_TREE="/home/qinhaiyan/glm52-goal-runs/19-moe_w13_decode_kernel/sglang"
PYTHON_BIN="${HARNESS_ROOT}/.venv/bin/python"

export CUDA_VISIBLE_DEVICES=0
export SGLANG_ROOT="${SGLANG_TREE}"
export PYTHONPATH="${SGLANG_TREE}/python:${HARNESS_ROOT}"
export SGLANG_JIT_DEEPGEMM_PRECOMPILE=0
export SGLANG_DG_CACHE_DIR="${EVIDENCE_DIR}/nvfp4_stock_jit_cache"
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
  --format=csv,noheader > "${EVIDENCE_DIR}/raw/nvfp4_gpu_inventory.csv"

"${PYTHON_BIN}" "${EVIDENCE_DIR}/capture_runtime.py" \
  moe_w13_grouped_nvfp4_decode_m16 \
  --output "${EVIDENCE_DIR}/raw/nvfp4_runtime_m16.json" \
  > "${EVIDENCE_DIR}/raw/nvfp4_runtime_m16.log" 2>&1
"${PYTHON_BIN}" "${EVIDENCE_DIR}/capture_runtime.py" \
  moe_w13_grouped_nvfp4_decode_m32 \
  --output "${EVIDENCE_DIR}/raw/nvfp4_runtime_m32.json" \
  > "${EVIDENCE_DIR}/raw/nvfp4_runtime_m32.log" 2>&1

for bucket in m16 m32; do
  task="moe_w13_grouped_nvfp4_decode_${bucket}"
  for trial in 1 2 3; do
    "${HARNESS_ROOT}/serving_native/run.sh" "${task}" \
      --warmup 5 --repeat 20 \
      --output "${EVIDENCE_DIR}/raw/nvfp4_stock_${bucket}_trial${trial}.json" \
      > "${EVIDENCE_DIR}/raw/nvfp4_stock_${bucket}_trial${trial}.log" 2>&1
  done
done
