#!/usr/bin/env bash
set -euo pipefail

KERNEL_HARNESS_ROOT=/home/qinhaiyan/glm52-goal-runs/15-indexer_wq_b_decode/kernel-harness
SGLANG_WORKTREE_ROOT=/home/qinhaiyan/glm52-goal-runs/15-indexer_wq_b_decode/sglang
RUN_DIR="${KERNEL_HARNESS_ROOT}/profile/indexer-wq-b-sms-integrated-20260723"
REPORTS_DIR="${RUN_DIR}/reports"
ANALYSIS_DIR="${RUN_DIR}/analysis"
PYTHON="${KERNEL_HARNESS_ROOT}/.venv/bin/python"
NSYS=/usr/local/cuda/bin/nsys
GRAPH_HELPER="${KERNEL_HARNESS_ROOT}/profile/indexer-wq-b-production-graph-20260723/harness/compare_graph.py"
CANDIDATE="${KERNEL_HARNESS_ROOT}/serving_native/candidates/indexer_wq_b_sms_dispatch.py"

mkdir -p "${REPORTS_DIR}" "${ANALYSIS_DIR}"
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
  --format=csv,noheader
"${PYTHON}" "${KERNEL_HARNESS_ROOT}/testbench/bin/check_env.py" \
  | tee "${ANALYSIS_DIR}/check_env.txt"
git -C "${KERNEL_HARNESS_ROOT}" rev-parse HEAD
git -C "${KERNEL_HARNESS_ROOT}" status --short
git -C "${SGLANG_WORKTREE_ROOT}" rev-parse HEAD
git -C "${SGLANG_WORKTREE_ROOT}" status --short
sha256sum \
  "${GRAPH_HELPER}" \
  "${CANDIDATE}" \
  "${KERNEL_HARNESS_ROOT}/serving_native/indexer_region.py" \
  "${SGLANG_WORKTREE_ROOT}/python/sglang/srt/layers/attention/dsa/dsa_indexer.py" \
  "${SGLANG_WORKTREE_ROOT}/python/sglang/srt/layers/glm52_opt/dispatch.py" \
  "${SGLANG_WORKTREE_ROOT}/python/sglang/srt/layers/glm52_opt/registry.py" \
  | tee "${ANALYSIS_DIR}/source_sha256.txt"

run_pair() {
  local task=$1
  local tag=$2
  local hit_file="${REPORTS_DIR}/${tag}_hits.json"
  SGLANG_GLM52_OPT_HIT_FILE="${hit_file}" \
    "${PYTHON}" "${GRAPH_HELPER}" "${task}" "${CANDIDATE}" \
      --repeat 200 \
      --output "${REPORTS_DIR}/${tag}.json" \
      | tee "${ANALYSIS_DIR}/${tag}.stdout.log"
}

profile_graph() {
  local task=$1
  local tag=$2
  local which=$3
  local base="${REPORTS_DIR}/nsys_${tag}_${which}"
  SGLANG_GLM52_OPT_HIT_FILE="${base}_hits.json" \
    "${NSYS}" profile \
      --force-overwrite=true \
      --trace=cuda,nvtx,osrt \
      --sample=none \
      --cpuctxsw=none \
      --cuda-graph-trace=node \
      --capture-range=cudaProfilerApi \
      --capture-range-end=stop \
      --output="${base}" \
      "${PYTHON}" "${GRAPH_HELPER}" "${task}" "${CANDIDATE}" \
        --profile "${which}"
  "${NSYS}" stats \
    --force-export=true \
    --report cuda_gpu_kern_sum,cuda_gpu_trace,cuda_kern_exec_trace \
    "${base}.nsys-rep" \
    | tee "${ANALYSIS_DIR}/nsys_${tag}_${which}_stats.txt"
}

M16_TASK=indexer_fused_prepare_store_fp8_decode_m16_eager_dual_stream
M32_TASK=indexer_fused_prepare_store_fp8_decode_m32_eager_dual_stream
for run in 1 2 3; do
  run_pair "${M16_TASK}" "integrated_region_graph_m16_run${run}"
  run_pair "${M32_TASK}" "integrated_region_graph_m32_run${run}"
done

for which in reference candidate; do
  profile_graph "${M16_TASK}" m16 "${which}"
  profile_graph "${M32_TASK}" m32 "${which}"
done

date --iso-8601=seconds
