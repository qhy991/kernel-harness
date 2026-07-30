#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/qinhaiyan/glm52-v2-goal-runs/worktrees/13-indexer-wk-weights-prefill/kernel-harness
SGLANG=/home/qinhaiyan/glm52-v2-goal-runs/worktrees/13-indexer-wk-weights-prefill/sglang
PROFILE="${ROOT}/profile/indexer-wk-weights-prefill-persistent-20260730"
CANDIDATE="${PROFILE}/candidates/cutlass_bf16_candidate.py"
MANIFEST="${1:?usage: run_candidate_session.sh MANIFEST OUTPUT_DIR}"
OUT="${2:?usage: run_candidate_session.sh MANIFEST OUTPUT_DIR}"

: "${CUDA_VISIBLE_DEVICES:?run only through with_flexible_gpu.sh}"
test -s "${MANIFEST}"
export TASK13_CUTLASS_MANIFEST="${MANIFEST}"
export SGLANG_ROOT="${SGLANG}"

guard_free_space() {
  local available_kib
  available_kib="$(df -Pk / | awk 'NR==2 {print $4}')"
  if (( available_kib < 8388608 )); then
    echo "refusing cache expansion below 8 GiB free" >&2
    exit 3
  fi
}

mkdir -p "${OUT}/nsys" "${OUT}/ncu"
guard_free_space

"${ROOT}/.venv/bin/python" "${PROFILE}/harness/validate_candidate.py" \
  --candidate "${CANDIDATE}" \
  --sglang-root "${SGLANG}" \
  --output "${OUT}/correctness.json" \
  >"${OUT}/correctness.log" 2>&1

"${ROOT}/.venv/bin/python" "${ROOT}/serving_native/runner.py" \
  --task indexer_wk_weights_prefill_m4096 \
  --candidate "${CANDIDATE}" \
  --execution-mode eager \
  --warmup 5 \
  --repeat 50 \
  --series 3 \
  --output "${OUT}/leaf.result.json" \
  | tee "${OUT}/leaf.runner.log"

"${ROOT}/.venv/bin/python" "${ROOT}/serving_native/runner.py" \
  --task indexer_fused_prepare_store_prefill_m4096_eager_dual_stream \
  --candidate "${CANDIDATE}" \
  --execution-mode eager \
  --warmup 5 \
  --repeat 50 \
  --series 3 \
  --output "${OUT}/region.result.json" \
  | tee "${OUT}/region.runner.log"

"${ROOT}/.venv/bin/python" "${ROOT}/serving_native/audit_result.py" \
  --json "${OUT}/leaf.result.json" \
  | tee "${OUT}/leaf.result.audit.json"
"${ROOT}/.venv/bin/python" "${ROOT}/serving_native/audit_result.py" \
  --json "${OUT}/region.result.json" \
  | tee "${OUT}/region.result.audit.json"

set +e
"${ROOT}/.venv/bin/python" "${PROFILE}/harness/audit_four_estimators.py" \
  "${OUT}/leaf.result.json" \
  "${OUT}/region.result.json" \
  --threshold 1.03 \
  --output "${OUT}/four_estimator_audit.json" \
  >"${OUT}/four_estimator_audit.log" 2>&1
performance_rc="$?"
set -e

nsys profile \
  --trace=cuda,nvtx \
  --sample=none \
  --cpuctxsw=none \
  --capture-range=cudaProfilerApi \
  --capture-range-end=stop \
  --force-overwrite=true \
  --output="${OUT}/nsys/region" \
  "${ROOT}/.venv/bin/python" "${PROFILE}/harness/profile_region_nsys.py" \
    --candidate "${CANDIDATE}" \
    --sglang-root "${SGLANG}" \
    --output "${OUT}/nsys/capture_manifest.json" \
  2>&1 | tee "${OUT}/nsys/profile.log"

nsys stats \
  --report cuda_gpu_trace:nvtx-name:base \
  --format csv \
  --force-export true \
  --force-overwrite true \
  --output "${OUT}/nsys/region" \
  "${OUT}/nsys/region.nsys-rep" \
  2>&1 | tee "${OUT}/nsys/stats.log"

trace_csv="${OUT}/nsys/region_cuda_gpu_trace_nvtx-name_base.csv"
test -s "${trace_csv}"
"${ROOT}/.venv/bin/python" "${PROFILE}/harness/analyze_nsys.py" \
  --csv "${trace_csv}" \
  --output "${OUT}/nsys/analysis.json" \
  | tee "${OUT}/nsys/analysis.log"

if (( performance_rc == 0 )); then
  for implementation in stock candidate; do
    ncu \
      --nvtx \
      --nvtx-include "task13-${implementation}-leaf/" \
      --target-processes application-only \
      --replay-mode kernel \
      --section LaunchStats \
      --section Occupancy \
      --section SpeedOfLight \
      --section SchedulerStats \
      --section MemoryWorkloadAnalysis \
      --import-sass yes \
      --force-overwrite \
      --export "${OUT}/ncu/${implementation}" \
      "${ROOT}/.venv/bin/python" "${PROFILE}/harness/profile_leaf_ncu.py" \
        --implementation "${implementation}" \
        --candidate "${CANDIDATE}" \
        --sglang-root "${SGLANG}" \
      2>&1 | tee "${OUT}/ncu/${implementation}.log"
    ncu --import "${OUT}/ncu/${implementation}.ncu-rep" \
      --csv --page raw \
      >"${OUT}/ncu/${implementation}.raw.csv"
  done
fi

guard_free_space
exit "${performance_rc}"
