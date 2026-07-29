#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/qinhaiyan/glm52-v2-goal-runs/worktrees/10-indexer-wq-b-decode/kernel-harness
SGLANG_ROOT=/home/qinhaiyan/glm52-v2-goal-runs/worktrees/10-indexer-wq-b-decode/sglang
EVIDENCE_ROOT="${ROOT}/serving_native/evidence/glm52_prod_10_indexer_wq_b_decode_1sm"
OUT="${1:?usage: run_a0_leaf_identity.sh OUTPUT_DIR}"
PY="${ROOT}/.venv/bin/python"
CANDIDATE="${ROOT}/serving_native/candidates/reference.py"

: "${CUDA_VISIBLE_DEVICES:?run only through with_flexible_gpu.sh}"
: "${DG_JIT_CACHE_DIR:?Task 10 DG_JIT_CACHE_DIR is required}"
: "${SGLANG_DG_CACHE_DIR:?Task 10 SGLANG_DG_CACHE_DIR is required}"
: "${TRITON_CACHE_DIR:?Task 10 TRITON_CACHE_DIR is required}"
: "${TORCH_EXTENSIONS_DIR:?Task 10 TORCH_EXTENSIONS_DIR is required}"
: "${CUDA_CACHE_PATH:?Task 10 CUDA_CACHE_PATH is required}"
: "${XDG_CACHE_HOME:?Task 10 XDG_CACHE_HOME is required}"

mkdir -p "${OUT}"
export SGLANG_ROOT
export SGLANG_GLM52_OPT=0
export SGLANG_GLM52_OPT_PROFILE=serving_safe
export PYTHONPATH="${SGLANG_ROOT}/python:${ROOT}:${PYTHONPATH:-}"

git -C "${ROOT}" status --short --branch >"${OUT}/kernel_harness_git.txt"
git -C "${ROOT}" rev-parse HEAD >>"${OUT}/kernel_harness_git.txt"
git -C "${SGLANG_ROOT}" status --short --branch >"${OUT}/sglang_git.txt"
git -C "${SGLANG_ROOT}" rev-parse HEAD >>"${OUT}/sglang_git.txt"
df -B1 / >"${OUT}/disk_before.txt"
nvidia-smi \
  --query-gpu=index,uuid,name,driver_version,compute_cap,clocks.current.sm,clocks.current.memory,pstate \
  --format=csv,noheader,nounits >"${OUT}/gpu_before.csv"
"${PY}" "${ROOT}/testbench/bin/check_env.py" >"${OUT}/check_env.txt" 2>&1

results=()
for m in 16 32; do
  for mode in eager cuda_graph; do
    stem="linear_indexer_wq_b_decode_m${m}_${mode}_identity"
    "${ROOT}/serving_native/run.sh" "linear_indexer_wq_b_decode_m${m}" \
      --candidate "${CANDIDATE}" \
      --execution-mode "${mode}" \
      --series 3 \
      --warmup 3 \
      --repeat 50 \
      --output "${OUT}/${stem}.json" \
      >"${OUT}/${stem}.log" 2>&1
    "${PY}" "${ROOT}/serving_native/audit_result.py" \
      "${OUT}/${stem}.json" --json >"${OUT}/${stem}.audit.json"
    results+=("${OUT}/${stem}.json")
  done
done

"${PY}" "${EVIDENCE_ROOT}/audit_identity_estimators.py" "${results[@]}" \
  >"${OUT}/identity_four_estimator_audit.json"

nvidia-smi \
  --query-gpu=index,uuid,name,driver_version,compute_cap,clocks.current.sm,clocks.current.memory,pstate \
  --format=csv,noheader,nounits >"${OUT}/gpu_after.csv"
df -B1 / >"${OUT}/disk_after.txt"

find "${OUT}" -maxdepth 1 -type f ! -name SHA256SUMS -print0 \
  | sort -z \
  | xargs -0 sha256sum >"${OUT}/SHA256SUMS"
