#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/qinhaiyan/glm52-v2-goal-runs/worktrees/04-attn-q-b-prefill/kernel-harness
SGLANG_ROOT=/home/qinhaiyan/glm52-v2-goal-runs/worktrees/04-attn-q-b-prefill/sglang
CACHE=/home/qinhaiyan/glm52-v2-goal-runs/cache/04-attn_q_b_prefill
OUT="${1:?usage: run_a1_mnk_boundaries.sh OUTPUT_DIR}"
CANDIDATE=serving_native/candidates/attn_q_b_prefill_deepgemm_mnk.py

: "${CUDA_VISIBLE_DEVICES:?run only through with_flexible_gpu.sh}"
export SGLANG_ROOT
export DG_JIT_CACHE_DIR="${CACHE}/sglang_deep_gemm"
export SGLANG_DG_CACHE_DIR="${CACHE}/sglang_deep_gemm"
export TRITON_CACHE_DIR="${CACHE}/triton"
export TORCH_EXTENSIONS_DIR="${CACHE}/torch_extensions"

mkdir -p "${OUT}"
cd "${ROOT}"

run_one() {
  local task="$1"
  local mode="$2"
  local stem="$3"
  .venv/bin/python serving_native/runner.py \
    --task "${task}" \
    --candidate "${CANDIDATE}" \
    --execution-mode "${mode}" \
    --warmup 5 \
    --repeat 50 \
    --series 3 \
    --output "${OUT}/${stem}.json" \
    >"${OUT}/${stem}.log" 2>&1
}

run_one linear_attn_q_b_prefill_m4096 cuda_graph leaf_graph
run_one \
  linear_attn_q_b_fp8_linear_apply_prefill_m4096 \
  eager \
  apply_eager
run_one \
  linear_attn_q_b_fp8_linear_apply_prefill_m4096 \
  cuda_graph \
  apply_graph
run_one \
  linear_attn_q_b_query_preparation_prefill_m4096 \
  eager \
  region_eager
run_one \
  linear_attn_q_b_query_preparation_prefill_m4096 \
  cuda_graph \
  region_graph
