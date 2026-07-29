#!/usr/bin/env bash
set -uo pipefail

ROOT=/home/qinhaiyan/glm52-v2-goal-runs/worktrees/04-attn-q-b-prefill/kernel-harness
SGLANG_ROOT=/home/qinhaiyan/glm52-v2-goal-runs/worktrees/04-attn-q-b-prefill/sglang
CACHE=/home/qinhaiyan/glm52-v2-goal-runs/cache/04-attn_q_b_prefill
OUT="${1:?usage: run_b1_leaf.sh OUTPUT_DIR}"

: "${CUDA_VISIBLE_DEVICES:?run only through with_flexible_gpu.sh}"
export SGLANG_ROOT
export DG_JIT_CACHE_DIR="${CACHE}/sglang_deep_gemm"
export SGLANG_DG_CACHE_DIR="${CACHE}/sglang_deep_gemm"
export TRITON_CACHE_DIR="${CACHE}/triton"
export TORCH_EXTENSIONS_DIR="${CACHE}/torch_extensions"
export TASK04_CUTLASS_CACHE_DIR="${CACHE}/cutlass_build/b1"
export CUDA_CACHE_PATH="${CACHE}/cuda_cache"

mkdir -p "${OUT}"
cd "${ROOT}"
: >"${OUT}/runner_exit_codes.tsv"

run_one() {
  local variant="$1"
  local candidate="$2"
  local status
  .venv/bin/python serving_native/runner.py \
    --task linear_attn_q_b_prefill_m4096 \
    --candidate "serving_native/candidates/${candidate}.py" \
    --execution-mode eager \
    --warmup 5 \
    --repeat 50 \
    --series 3 \
    --output "${OUT}/${variant}_leaf_eager.json" \
    >"${OUT}/${variant}_leaf_eager.log" 2>&1
  status=$?
  printf '%s\t%s\n' "${variant}" "${status}" \
    >>"${OUT}/runner_exit_codes.tsv"
  test -s "${OUT}/${variant}_leaf_eager.json"
  .venv/bin/python \
    serving_native/evidence/glm52_prod_04_attn_q_b_prefill_2sm/audit_four_estimators.py \
    "${OUT}/${variant}_leaf_eager.json" \
    >"${OUT}/${variant}_leaf_eager.four_estimators.json"
}

run_one \
  direct_128 \
  attn_q_b_prefill_cutlass_b1_direct128
run_one \
  direct_256 \
  attn_q_b_prefill_cutlass_b1_direct256
run_one \
  transpose_128 \
  attn_q_b_prefill_cutlass_b1_transpose128
