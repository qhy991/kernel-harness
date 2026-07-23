#!/usr/bin/env bash
set -euo pipefail

KERNEL_HARNESS_ROOT=/home/qinhaiyan/glm52-goal-runs/15-indexer_wq_b_decode/kernel-harness
SGLANG_WORKTREE_ROOT=/home/qinhaiyan/glm52-goal-runs/15-indexer_wq_b_decode/sglang
RUN_DIR="${KERNEL_HARNESS_ROOT}/profile/indexer-wq-b-sms-tp4-diagnostic-20260723"
ANALYSIS_DIR="${RUN_DIR}/analysis"
PYTHON="${KERNEL_HARNESS_ROOT}/.venv/bin/python"
TORCHRUN="${KERNEL_HARNESS_ROOT}/.venv/bin/torchrun"
DRIVER="${RUN_DIR}/harness/run_four_rank.py"

mkdir -p "${ANALYSIS_DIR}" "${RUN_DIR}/reports"
exec > >(tee -a "${ANALYSIS_DIR}/collection.log") 2>&1

export SGLANG_ROOT="${SGLANG_WORKTREE_ROOT}"
export SGLANG_GLM52_OPT=0
export SGLANG_GLM52_OPT_PROFILE=serving_safe
unset SGLANG_GLM52_OPT_OPS
unset SGLANG_GLM52_OPT_M_BUCKETS
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${SGLANG_WORKTREE_ROOT}/python:${KERNEL_HARNESS_ROOT}:${PYTHONPATH:-}"

date --iso-8601=seconds
nvidia-smi \
  --query-gpu=index,uuid,name,pci.bus_id,clocks.current.sm,clocks.max.sm,power.limit \
  --format=csv,noheader \
  | tee "${ANALYSIS_DIR}/gpu_topology.txt"
"${PYTHON}" "${KERNEL_HARNESS_ROOT}/testbench/bin/check_env.py" \
  | tee "${ANALYSIS_DIR}/check_env.txt"
git -C "${KERNEL_HARNESS_ROOT}" rev-parse HEAD
git -C "${KERNEL_HARNESS_ROOT}" status --short
git -C "${SGLANG_WORKTREE_ROOT}" rev-parse HEAD
git -C "${SGLANG_WORKTREE_ROOT}" status --short
sha256sum \
  "${DRIVER}" \
  "${KERNEL_HARNESS_ROOT}/serving_native/indexer_region.py" \
  "${SGLANG_WORKTREE_ROOT}/python/sglang/srt/layers/attention/dsa/dsa_indexer.py" \
  "${SGLANG_WORKTREE_ROOT}/python/sglang/srt/layers/glm52_opt/dispatch.py" \
  "${SGLANG_WORKTREE_ROOT}/python/sglang/srt/layers/glm52_opt/registry.py" \
  | tee "${ANALYSIS_DIR}/source_sha256.txt"

"${TORCHRUN}" --standalone --nproc_per_node=4 "${DRIVER}"
date --iso-8601=seconds
