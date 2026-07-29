#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/qinhaiyan/glm52-v2-goal-runs/worktrees/10-indexer-wq-b-decode/kernel-harness
EVIDENCE_ROOT="${ROOT}/serving_native/evidence/glm52_prod_10_indexer_wq_b_decode_1sm"
OUT="${1:?usage: run_stock_a0.sh OUTPUT_DIR}"
PY="${ROOT}/.venv/bin/python"

: "${CUDA_VISIBLE_DEVICES:?run only through with_flexible_gpu.sh}"
: "${DG_JIT_CACHE_DIR:?Task 10 DG_JIT_CACHE_DIR is required}"
: "${SGLANG_DG_CACHE_DIR:?Task 10 SGLANG_DG_CACHE_DIR is required}"
: "${TRITON_CACHE_DIR:?Task 10 TRITON_CACHE_DIR is required}"
: "${TORCH_EXTENSIONS_DIR:?Task 10 TORCH_EXTENSIONS_DIR is required}"
: "${CUDA_CACHE_PATH:?Task 10 CUDA_CACHE_PATH is required}"
: "${XDG_CACHE_HOME:?Task 10 XDG_CACHE_HOME is required}"

mkdir -p "${OUT}"
export SGLANG_ROOT=/home/qinhaiyan/glm52-v2-goal-runs/worktrees/10-indexer-wq-b-decode/sglang
export PYTHONPATH="${SGLANG_ROOT}/python:${ROOT}:${PYTHONPATH:-}"
export SGLANG_GLM52_OPT=0
export SGLANG_GLM52_OPT_PROFILE=serving_safe

for run in 1 2; do
  "${PY}" "${EVIDENCE_ROOT}/capture_stock_reachability.py" \
    >"${OUT}/stock_reachability_run${run}.json" \
    2>"${OUT}/stock_reachability_run${run}.log"
done

"${EVIDENCE_ROOT}/capture_stock_topology.sh" "${OUT}/stock_topology"
"${PY}" "${EVIDENCE_ROOT}/audit_stock_reproducibility.py" \
  "${OUT}/stock_reachability_run1.json" \
  "${OUT}/stock_reachability_run2.json" \
  "${OUT}/stock_topology" \
  >"${OUT}/stock_reproducibility_audit.json"

find "${OUT}" -maxdepth 2 -type f ! -name SHA256SUMS -print0 \
  | sort -z \
  | xargs -0 sha256sum >"${OUT}/SHA256SUMS"
