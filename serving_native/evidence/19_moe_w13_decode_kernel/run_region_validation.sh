#!/usr/bin/env bash
set -euo pipefail

HARNESS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
EVIDENCE_DIR="${HARNESS_ROOT}/serving_native/evidence/19_moe_w13_decode_kernel"
SGLANG_TREE="/home/qinhaiyan/glm52-goal-runs/19-moe_w13_decode_kernel/sglang"
CANDIDATE="${HARNESS_ROOT}/serving_native/candidates/moe_w13_deepgemm_overlay_region.py"
PYTHON_BIN="${HARNESS_ROOT}/.venv/bin/python"

export CUDA_VISIBLE_DEVICES=0
export SGLANG_ROOT="${SGLANG_TREE}"
export PYTHONPATH="${SGLANG_TREE}/python:${HARNESS_ROOT}"
export SGLANG_JIT_DEEPGEMM_PRECOMPILE=0
export SGLANG_DG_CACHE_DIR="${EVIDENCE_DIR}/region_stock_jit_cache"
export DG_JIT_CACHE_DIR="${SGLANG_DG_CACHE_DIR}"
export SGLANG_GLM52_DEEPGEMM_VARIANT="w13-bm32-a674bcf69"
export SGLANG_GLM52_DEEPGEMM_MANIFEST="${SGLANG_TREE}/third_party/deepgemm_glm52/manifest.json"
export DG_JIT_DEBUG=0
export DG_PRINT_CONFIGS=0
export DG_JIT_PRINT_COMPILER_COMMAND=0
export DG_JIT_PTXAS_VERBOSE=0
export DG_JIT_PTXAS_CHECK=0
export DG_JIT_WITH_LINEINFO=1
export DG_JIT_DUMP_PTX=1
export DG_JIT_DUMP_SASS=1

mkdir -p "${EVIDENCE_DIR}/raw" "${SGLANG_DG_CACHE_DIR}"
nvidia-smi --query-gpu=index,uuid,name,pci.bus_id,clocks.sm,clocks.mem,power.limit \
  --format=csv,noheader > "${EVIDENCE_DIR}/raw/region_gpu_inventory.csv"

for bucket in m16 m32 m16_current_source_m5 m32_current_source_m9; do
  task="moe_compute_region_decode_${bucket}"
  for trial in 1 2 3; do
    "${HARNESS_ROOT}/serving_native/run.sh" "${task}" \
      --candidate "${CANDIDATE}" \
      --warmup 10 --repeat 100 \
      --output "${EVIDENCE_DIR}/raw/region_eager_${bucket}_trial${trial}.json" \
      > "${EVIDENCE_DIR}/raw/region_eager_${bucket}_trial${trial}.log" 2>&1
  done
done

"${PYTHON_BIN}" "${EVIDENCE_DIR}/validate_region_graph.py" \
  --repeat 100 --trials 3 \
  --output "${EVIDENCE_DIR}/raw/region_graph.json" \
  > "${EVIDENCE_DIR}/raw/region_graph.log" 2>&1
