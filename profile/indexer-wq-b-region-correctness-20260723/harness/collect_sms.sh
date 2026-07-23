#!/usr/bin/env bash
set -euo pipefail

KERNEL_HARNESS_ROOT=/home/qinhaiyan/glm52-goal-runs/15-indexer_wq_b_decode/kernel-harness
SGLANG_WORKTREE_ROOT=/home/qinhaiyan/glm52-goal-runs/15-indexer_wq_b_decode/sglang
RUN_DIR="${KERNEL_HARNESS_ROOT}/profile/indexer-wq-b-region-correctness-20260723"
PYTHON="${KERNEL_HARNESS_ROOT}/.venv/bin/python"
NSYS=/usr/local/cuda/bin/nsys
PORTFOLIO="${RUN_DIR}/reports/sms_budget_portfolio.json"

mkdir -p "${RUN_DIR}/analysis" "${RUN_DIR}/reports"
exec > >(tee -a "${RUN_DIR}/analysis/sms_collection.log") 2>&1

export SGLANG_ROOT="${SGLANG_WORKTREE_ROOT}"
export SGLANG_GLM52_OPT=0
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${SGLANG_WORKTREE_ROOT}/python:${KERNEL_HARNESS_ROOT}:${PYTHONPATH:-}"

date --iso-8601=seconds
nvidia-smi \
  --query-gpu=index,uuid,name,pci.bus_id,clocks.current.sm,clocks.max.sm,power.limit \
  --format=csv,noheader
"${PYTHON}" "${KERNEL_HARNESS_ROOT}/testbench/bin/check_env.py" \
  | tee "${RUN_DIR}/analysis/sms_check_env.txt"
git -C "${KERNEL_HARNESS_ROOT}" rev-parse HEAD
git -C "${SGLANG_WORKTREE_ROOT}" rev-parse HEAD
sha256sum \
  "${RUN_DIR}/harness/evaluate_sms_portfolio.py" \
  "${RUN_DIR}/harness/profile_sms_region.py" \
  "${KERNEL_HARNESS_ROOT}/serving_native/indexer_region.py" \
  "${SGLANG_WORKTREE_ROOT}/python/sglang/srt/layers/attention/dsa/dsa_indexer.py" \
  | tee "${RUN_DIR}/analysis/sms_source_sha256.txt"

"${PYTHON}" "${RUN_DIR}/harness/evaluate_sms_portfolio.py" \
  --repeat 50 \
  --output "${PORTFOLIO}" \
  | tee "${RUN_DIR}/analysis/sms_budget_portfolio.stdout.log"

profile_selected() {
  local task=$1
  local tag=$2
  local selected_sms
  selected_sms=$(
    jq -r \
      --arg task "${task}" \
      '.tasks[] | select(.task == $task) |
       [.rows[] | select(.status == "passed")] |
       max_by(.graph_replay.paired_p50_speedup) | .num_sms' \
      "${PORTFOLIO}"
  )
  echo "${tag} selected_num_sms=${selected_sms}" \
    | tee -a "${RUN_DIR}/analysis/selected_sms.txt"

  for execution in eager graph; do
    for which in reference candidate; do
      local base="${RUN_DIR}/reports/nsys_sms_${tag}_${execution}_${which}"
      "${NSYS}" profile \
        --force-overwrite=true \
        --trace=cuda,nvtx,osrt \
        --sample=none \
        --cpuctxsw=none \
        --cuda-graph-trace=node \
        --capture-range=cudaProfilerApi \
        --capture-range-end=stop \
        --output="${base}" \
        "${PYTHON}" "${RUN_DIR}/harness/profile_sms_region.py" \
          "${task}" \
          --num-sms "${selected_sms}" \
          --which "${which}" \
          --execution "${execution}"
      "${NSYS}" stats \
        --force-export=true \
        --report cuda_gpu_kern_sum,cuda_gpu_trace,cuda_kern_exec_trace \
        "${base}.nsys-rep" \
        | tee "${RUN_DIR}/analysis/nsys_sms_${tag}_${execution}_${which}_stats.txt"
    done
  done
}

: > "${RUN_DIR}/analysis/selected_sms.txt"
profile_selected \
  indexer_fused_prepare_store_fp8_decode_m16_eager_dual_stream \
  m16
profile_selected \
  indexer_fused_prepare_store_fp8_decode_m32_eager_dual_stream \
  m32

date --iso-8601=seconds
