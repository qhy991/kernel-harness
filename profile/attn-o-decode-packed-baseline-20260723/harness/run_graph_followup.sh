#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
RUN_DIR="${ROOT}/profile/attn-o-decode-packed-baseline-20260723"
HARNESS="${RUN_DIR}/harness"
REPORTS="${RUN_DIR}/reports"
BENCH="${RUN_DIR}/benchmarks"
PY="${ROOT}/.venv/bin/python"
SGLANG_ROOT="/home/qinhaiyan/glm52-goal-runs/10-attn_o_decode_baseline/sglang"

export SGLANG_ROOT
export PYTHONPATH="${SGLANG_ROOT}/python:${ROOT}:${PYTHONPATH:-}"
export SGLANG_GLM52_ENV_FILE="${HARNESS}/empty_glm52.env"
export SGLANG_GLM52_OPT_HIT_FILE="${BENCH}/glm52_opt_followup_hits.json"
export SGLANG_JIT_DEEPGEMM_PRECOMPILE="0"
export TORCH_CUDA_ARCH_LIST="10.0"

if [[ -e "${RUN_DIR}/graph_followup.complete" ]]; then
  echo "refusing to overwrite completed graph follow-up: ${RUN_DIR}" >&2
  exit 3
fi

date -u +%FT%TZ > "${RUN_DIR}/graph_followup.started"

export SGLANG_DG_CACHE_DIR="${HARNESS}/dg_cache/integrated_followup"
for trial in 1 2 3; do
  for m in 16 32; do
    "${ROOT}/serving_native/run.sh" "linear_attn_o_decode_m${m}" \
      --candidate "${HARNESS}/integrated_o_proj_candidate.py" \
      --warmup 5 --repeat 30 \
      --output "${BENCH}/integrated_m${m}_trial${trial}.json" \
      > "${BENCH}/integrated_m${m}_trial${trial}.log" 2>&1
  done
done

for m in 16 32; do
  SGLANG_DG_CACHE_DIR="${HARNESS}/dg_cache/graph_followup_m${m}" \
    "${PY}" "${HARNESS}/profile_driver.py" --m "${m}" \
    --graph-check --repeat 50 \
    --output "${BENCH}/graph_followup_m${m}.json" \
    > "${BENCH}/graph_followup_m${m}.log" 2>&1

  for variant in layer_stock layer_candidate; do
    tag="${variant}_graphnode_m${m}"
    SGLANG_DG_CACHE_DIR="${HARNESS}/dg_cache/nsys_${tag}" \
      nsys profile \
      --trace=cuda,nvtx,osrt \
      --sample=none \
      --cpuctxsw=none \
      --cuda-graph-trace=node \
      --cuda-event-trace=true \
      --capture-range=cudaProfilerApi \
      --capture-range-end=stop \
      --force-overwrite=true \
      --output="${REPORTS}/nsys_${tag}" \
      "${PY}" "${HARNESS}/profile_driver.py" --m "${m}" \
      --variant "${variant}" --graph-profile --profile-repeats 10 \
      --cuda-profiler-range \
      > "${REPORTS}/nsys_${tag}.log" 2>&1
  done
done

date -u +%FT%TZ > "${RUN_DIR}/graph_followup.complete"
