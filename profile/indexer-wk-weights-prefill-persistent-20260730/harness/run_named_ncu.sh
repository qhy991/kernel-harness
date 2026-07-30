#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/qinhaiyan/glm52-v2-goal-runs/worktrees/13-indexer-wk-weights-prefill/kernel-harness
SGLANG=/home/qinhaiyan/glm52-v2-goal-runs/worktrees/13-indexer-wk-weights-prefill/sglang
PROFILE="${ROOT}/profile/indexer-wk-weights-prefill-persistent-20260730"
CANDIDATE="${PROFILE}/candidates/cutlass_bf16_candidate.py"
MANIFEST="${1:?usage: run_named_ncu.sh MANIFEST OUTPUT_DIR}"
OUT="${2:?usage: run_named_ncu.sh MANIFEST OUTPUT_DIR}"

: "${CUDA_VISIBLE_DEVICES:?run only through with_flexible_gpu.sh}"
test -s "${MANIFEST}"
export TASK13_CUTLASS_MANIFEST="${MANIFEST}"
export SGLANG_ROOT="${SGLANG}"

available_kib="$(df -Pk / | awk 'NR==2 {print $4}')"
if (( available_kib < 8388608 )); then
  echo "refusing profiler cache expansion below 8 GiB free" >&2
  exit 3
fi
mkdir -p "${OUT}"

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
    --export "${OUT}/${implementation}" \
    "${ROOT}/.venv/bin/python" "${PROFILE}/harness/profile_leaf_ncu.py" \
      --implementation "${implementation}" \
      --candidate "${CANDIDATE}" \
      --sglang-root "${SGLANG}" \
    2>&1 | tee "${OUT}/${implementation}.log"
  ncu --import "${OUT}/${implementation}.ncu-rep" \
    --csv --page raw \
    >"${OUT}/${implementation}.raw.csv"
done
