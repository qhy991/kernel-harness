#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/qinhaiyan/glm52-v2-goal-runs/worktrees/04-attn-q-b-prefill/kernel-harness
SGLANG_ROOT=/home/qinhaiyan/glm52-v2-goal-runs/worktrees/04-attn-q-b-prefill/sglang
CACHE=/home/qinhaiyan/glm52-v2-goal-runs/cache/04-attn_q_b_prefill
OUT="${1:?usage: run_a1_leaf.sh OUTPUT_DIR}"

: "${CUDA_VISIBLE_DEVICES:?run only through with_flexible_gpu.sh}"
export SGLANG_ROOT
export DG_JIT_CACHE_DIR="${CACHE}/sglang_deep_gemm"
export SGLANG_DG_CACHE_DIR="${CACHE}/sglang_deep_gemm"
export TRITON_CACHE_DIR="${CACHE}/triton"
export TORCH_EXTENSIONS_DIR="${CACHE}/torch_extensions"

mkdir -p "${OUT}"
cd "${ROOT}"

run_one() {
  local variant="$1"
  .venv/bin/python serving_native/runner.py \
    --task linear_attn_q_b_prefill_m4096 \
    --candidate \
      "serving_native/candidates/attn_q_b_prefill_deepgemm_${variant}.py" \
    --execution-mode eager \
    --warmup 5 \
    --repeat 50 \
    --series 3 \
    --output "${OUT}/${variant}_leaf_eager.json" \
    >"${OUT}/${variant}_leaf_eager.log" 2>&1
}

run_one dynamic
run_one nk
run_one mnk
