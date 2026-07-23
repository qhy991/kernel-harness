#!/usr/bin/env bash
set -euo pipefail

KERNEL_HARNESS_ROOT=/home/qinhaiyan/glm52-goal-runs/15-indexer_wq_b_decode/kernel-harness
SGLANG_WORKTREE_ROOT=/home/qinhaiyan/glm52-goal-runs/15-indexer_wq_b_decode/sglang
RUN_DIR="${KERNEL_HARNESS_ROOT}/profile/indexer-wq-b-region-correctness-20260723"
PYTHON="${KERNEL_HARNESS_ROOT}/.venv/bin/python"

mkdir -p "${RUN_DIR}/analysis" "${RUN_DIR}/reports"
exec > >(tee -a "${RUN_DIR}/analysis/collection.log") 2>&1

export SGLANG_ROOT="${SGLANG_WORKTREE_ROOT}"
export SGLANG_GLM52_OPT=0
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${SGLANG_WORKTREE_ROOT}/python:${KERNEL_HARNESS_ROOT}:${PYTHONPATH:-}"

date --iso-8601=seconds
nvidia-smi \
  --query-gpu=index,uuid,name,pci.bus_id,clocks.current.sm,clocks.max.sm,power.limit \
  --format=csv,noheader
"${PYTHON}" "${KERNEL_HARNESS_ROOT}/testbench/bin/check_env.py" \
  | tee "${RUN_DIR}/analysis/check_env.txt"
git -C "${KERNEL_HARNESS_ROOT}" rev-parse HEAD
git -C "${KERNEL_HARNESS_ROOT}" status --short
git -C "${SGLANG_WORKTREE_ROOT}" rev-parse HEAD
git -C "${SGLANG_WORKTREE_ROOT}" status --short
sha256sum \
  "${RUN_DIR}/harness/diagnose_region.py" \
  "${KERNEL_HARNESS_ROOT}/serving_native/indexer_region.py" \
  "${SGLANG_WORKTREE_ROOT}/python/sglang/srt/layers/glm52_opt/kernels/indexer_wq_b_packed.py" \
  | tee "${RUN_DIR}/analysis/source_sha256.txt"

"${PYTHON}" "${RUN_DIR}/harness/diagnose_region.py" \
  --output "${RUN_DIR}/reports/region_consumer_correctness.json" \
  | tee "${RUN_DIR}/analysis/region_consumer_correctness.stdout.log"

"${PYTHON}" "${RUN_DIR}/harness/evaluate_tile_variants.py" \
  --repeat 100 \
  --output "${RUN_DIR}/reports/tile_variant_portfolio.json" \
  | tee "${RUN_DIR}/analysis/tile_variant_portfolio.stdout.log"

date --iso-8601=seconds
