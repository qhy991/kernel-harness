#!/usr/bin/env bash
set -euo pipefail

KERNEL_HARNESS_ROOT=/home/qinhaiyan/glm52-goal-runs/15-indexer_wq_b_decode/kernel-harness
SGLANG_WORKTREE_ROOT=/home/qinhaiyan/glm52-goal-runs/15-indexer_wq_b_decode/sglang
RUN_DIR="${RUN_DIR:-${KERNEL_HARNESS_ROOT}/profile/indexer-wq-b-production-graph-20260723}"
REPORTS_DIR="${RUN_DIR}/reports"
ANALYSIS_DIR="${RUN_DIR}/analysis"
TRITON_RUN_CACHE="${REPORTS_DIR}/triton_cache"
HARNESS_DIR="${KERNEL_HARNESS_ROOT}/profile/indexer-wq-b-production-graph-20260723/harness"
GRAPH_HELPER="${HARNESS_DIR}/compare_graph.py"
MICRO_CANDIDATE="${KERNEL_HARNESS_ROOT}/serving_native/candidates/indexer_wq_b_sglang_dispatch.py"
REGION_CANDIDATE="${KERNEL_HARNESS_ROOT}/serving_native/candidates/indexer_wq_b_region_sglang.py"
REGION_SOURCE="${KERNEL_HARNESS_ROOT}/serving_native/indexer_region.py"
RUNNER="${KERNEL_HARNESS_ROOT}/serving_native/run.sh"
PYTHON="${KERNEL_HARNESS_ROOT}/.venv/bin/python"
NSYS=/usr/local/cuda/bin/nsys

mkdir -p "${REPORTS_DIR}" "${ANALYSIS_DIR}" "${TRITON_RUN_CACHE}"
exec > >(tee -a "${ANALYSIS_DIR}/collection.log") 2>&1

export SGLANG_ROOT="${SGLANG_WORKTREE_ROOT}"
export SGLANG_GLM52_OPT=0
unset SGLANG_GLM52_OPT_PROFILE
unset SGLANG_GLM52_OPT_OPS
unset SGLANG_GLM52_OPT_M_BUCKETS
unset SGLANG_GLM52_ALLOW_ABI_ADAPTER
unset SGLANG_GLM52_OPT_HIT_FILE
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
sha256sum \
  "${GRAPH_HELPER}" \
  "${MICRO_CANDIDATE}" \
  "${REGION_CANDIDATE}" \
  "${REGION_SOURCE}" \
  "${SGLANG_WORKTREE_ROOT}/python/sglang/srt/layers/glm52_opt/kernels/indexer_wq_b_packed.py" \
  "${SGLANG_WORKTREE_ROOT}/python/sglang/srt/layers/attention/dsa/dsa_indexer.py" \
  | tee "${ANALYSIS_DIR}/source_sha256.txt"

run_graph_pair() {
  local task_name=$1
  local candidate=$2
  local tag=$3
  "${PYTHON}" "${GRAPH_HELPER}" "${task_name}" "${candidate}" \
    --repeat 100 \
    --output "${REPORTS_DIR}/${tag}.json" \
    | tee "${ANALYSIS_DIR}/${tag}.stdout.log"
}

run_eager_pair() {
  local task_name=$1
  local tag=$2
  "${RUNNER}" "${task_name}" \
    --candidate "${REGION_CANDIDATE}" \
    --warmup 10 \
    --repeat 50 \
    --output "${REPORTS_DIR}/${tag}.json" \
    | tee "${ANALYSIS_DIR}/${tag}.stdout.log"
}

profile_eager_region() {
  local task_name=$1
  local which=$2
  local tag=$3
  local report_base="${REPORTS_DIR}/nsys_eager_${tag}_${which}"
  "${NSYS}" profile \
    --force-overwrite=true \
    --trace=cuda,nvtx,osrt \
    --sample=none \
    --cpuctxsw=none \
    --capture-range=cudaProfilerApi \
    --capture-range-end=stop \
    --output="${report_base}" \
    "${PYTHON}" "${GRAPH_HELPER}" "${task_name}" "${REGION_CANDIDATE}" \
      --eager-profile "${which}"
  "${NSYS}" stats \
    --force-export=true \
    --report cuda_gpu_kern_sum,cuda_gpu_trace,cuda_kern_exec_trace \
    "${report_base}.nsys-rep" \
    | tee "${ANALYSIS_DIR}/nsys_eager_${tag}_${which}_stats.txt"
}

profile_graph_region() {
  local task_name=$1
  local which=$2
  local tag=$3
  local report_base="${REPORTS_DIR}/nsys_graph_${tag}_${which}"
  "${NSYS}" profile \
    --force-overwrite=true \
    --trace=cuda,nvtx,osrt \
    --sample=none \
    --cpuctxsw=none \
    --cuda-graph-trace=node \
    --capture-range=cudaProfilerApi \
    --capture-range-end=stop \
    --output="${report_base}" \
    "${PYTHON}" "${GRAPH_HELPER}" "${task_name}" "${REGION_CANDIDATE}" \
      --profile "${which}"
  "${NSYS}" stats \
    --force-export=true \
    --report cuda_gpu_kern_sum,cuda_gpu_trace,cuda_kern_exec_trace \
    "${report_base}.nsys-rep" \
    | tee "${ANALYSIS_DIR}/nsys_graph_${tag}_${which}_stats.txt"
}

run_graph_pair \
  linear_indexer_wq_b_decode_m16 \
  "${MICRO_CANDIDATE}" \
  integrated_graph_m16
run_graph_pair \
  linear_indexer_wq_b_decode_m32 \
  "${MICRO_CANDIDATE}" \
  integrated_graph_m32

for run in 1 2 3; do
  run_eager_pair \
    indexer_fused_prepare_store_fp8_decode_m16_eager_dual_stream \
    "region_eager_m16_run${run}"
  run_eager_pair \
    indexer_fused_prepare_store_fp8_decode_m32_eager_dual_stream \
    "region_eager_m32_run${run}"
done

run_graph_pair \
  indexer_fused_prepare_store_fp8_decode_m16_eager_dual_stream \
  "${REGION_CANDIDATE}" \
  region_graph_m16
run_graph_pair \
  indexer_fused_prepare_store_fp8_decode_m32_eager_dual_stream \
  "${REGION_CANDIDATE}" \
  region_graph_m32

for which in reference candidate; do
  profile_eager_region \
    indexer_fused_prepare_store_fp8_decode_m16_eager_dual_stream \
    "${which}" \
    region_m16
  profile_eager_region \
    indexer_fused_prepare_store_fp8_decode_m32_eager_dual_stream \
    "${which}" \
    region_m32
done

for which in reference candidate; do
  profile_graph_region \
    indexer_fused_prepare_store_fp8_decode_m16_eager_dual_stream \
    "${which}" \
    region_m16
done

find "${TRITON_RUN_CACHE}" -type f -print \
  | sort \
  | tee "${ANALYSIS_DIR}/triton_cache_files.txt"
find "${TRITON_RUN_CACHE}" -type f -print0 \
  | sort -z \
  | xargs -0 -r sha256sum \
  | tee "${ANALYSIS_DIR}/triton_cache_sha256.txt"
date --iso-8601=seconds
