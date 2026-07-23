#!/usr/bin/env bash
set -euo pipefail

KERNEL_HARNESS_ROOT=/home/qinhaiyan/glm52-goal-runs/15-indexer_wq_b_decode/kernel-harness
SGLANG_WORKTREE_ROOT=/home/qinhaiyan/glm52-goal-runs/15-indexer_wq_b_decode/sglang
PROFILE_RUN_DIR="${KERNEL_HARNESS_ROOT}/profile/indexer-wq-b-packed-graph-v2-20260723"
REPORTS_DIR="${PROFILE_RUN_DIR}/reports"
ANALYSIS_DIR="${PROFILE_RUN_DIR}/analysis"
TRITON_RUN_CACHE="${REPORTS_DIR}/triton_cache"
COMPARE="${KERNEL_HARNESS_ROOT}/profile/indexer-wq-b-packed-graph-v1-20260723/harness/compare_graph.py"
CANDIDATE="${KERNEL_HARNESS_ROOT}/serving_native/candidates/indexer_wq_b_packed.py"
PYTHON="${KERNEL_HARNESS_ROOT}/.venv/bin/python"
NSYS=/usr/local/cuda/bin/nsys

mkdir -p "${REPORTS_DIR}" "${ANALYSIS_DIR}" "${TRITON_RUN_CACHE}"
exec > >(tee -a "${ANALYSIS_DIR}/collection.log") 2>&1

export SGLANG_ROOT="${SGLANG_WORKTREE_ROOT}"
export SGLANG_GLM52_OPT=0
unset SGLANG_GLM52_OPT_OPS
unset SGLANG_GLM52_OPT_M_BUCKETS
unset SGLANG_GLM52_ALLOW_ABI_ADAPTER
unset DG_JIT_CACHE_DIR
unset DG_JIT_DEBUG
unset DG_JIT_WITH_LINEINFO
unset DG_JIT_PTXAS_VERBOSE
unset DG_JIT_PTXAS_CHECK
unset DG_JIT_DUMP_PTX
unset DG_JIT_DUMP_SASS
unset DG_JIT_PRINT_COMPILER_COMMAND
unset DG_JIT_PRINT_LOAD_TIME
export TRITON_CACHE_DIR="${TRITON_RUN_CACHE}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${SGLANG_WORKTREE_ROOT}/python:${KERNEL_HARNESS_ROOT}:${PYTHONPATH:-}"

date --iso-8601=seconds
nvidia-smi \
  --query-gpu=index,uuid,name,pci.bus_id,clocks.current.sm,clocks.max.sm,power.limit \
  --format=csv,noheader
"${PYTHON}" "${KERNEL_HARNESS_ROOT}/testbench/bin/check_env.py" \
  | tee "${ANALYSIS_DIR}/check_env.txt"
git -C "${KERNEL_HARNESS_ROOT}" rev-parse HEAD
git -C "${KERNEL_HARNESS_ROOT}" status --short
git -C "${SGLANG_WORKTREE_ROOT}" rev-parse HEAD
git -C "${SGLANG_WORKTREE_ROOT}" status --short
sha256sum "${CANDIDATE}" "${COMPARE}" \
  | tee "${ANALYSIS_DIR}/source_sha256.txt"

"${PYTHON}" "${COMPARE}" --repeat 100 \
  --output "${REPORTS_DIR}/paired_graph.json" \
  | tee "${ANALYSIS_DIR}/paired_graph.stdout.log"

profile_graph() {
  local m=$1
  local which=$2
  local tag="m${m}_${which}"
  local report_base="${REPORTS_DIR}/nsys_${tag}"
  "${NSYS}" profile \
    --force-overwrite=true \
    --trace=cuda,nvtx,osrt \
    --cuda-graph-trace=node \
    --sample=none \
    --cpuctxsw=none \
    --capture-range=cudaProfilerApi \
    --capture-range-end=stop \
    --output="${report_base}" \
    "${PYTHON}" "${COMPARE}" --m "${m}" --profile "${which}"
  "${NSYS}" stats \
    --force-export=true \
    --report cuda_gpu_kern_sum,cuda_gpu_trace,cuda_kern_exec_trace \
    "${report_base}.nsys-rep" \
    | tee "${ANALYSIS_DIR}/nsys_${tag}_stats.txt"
}

profile_graph 16 reference
profile_graph 16 candidate
profile_graph 32 reference
profile_graph 32 candidate

find "${TRITON_RUN_CACHE}" -type f -print \
  | sort \
  | tee "${ANALYSIS_DIR}/triton_cache_files.txt"
find "${TRITON_RUN_CACHE}" -type f -print0 \
  | sort -z \
  | xargs -0 -r sha256sum \
  | tee "${ANALYSIS_DIR}/triton_cache_sha256.txt"
date --iso-8601=seconds
