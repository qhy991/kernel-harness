#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/qinhaiyan/glm52-v2-goal-runs/worktrees/13-indexer-wk-weights-prefill/kernel-harness
SGLANG=/home/qinhaiyan/glm52-v2-goal-runs/worktrees/13-indexer-wk-weights-prefill/sglang
CACHE=/home/qinhaiyan/glm52-v2-goal-runs/cache/13-indexer_wk_weights_prefill
PROFILE="${ROOT}/profile/indexer-wk-weights-prefill-persistent-20260730"
BUILDER="${PROFILE}/candidates/cutlass_bf16/build_variant.py"
CANDIDATE="${PROFILE}/candidates/cutlass_bf16_candidate.py"
VARIANT=persistent_clc_refine_128x64
TASK11_COMMIT=b14aac5a88d7204819dcb0f85f50757c81e20e54
OUT="${1:?usage: run_refinement_build.sh OUTPUT_DIR}"

: "${CUDA_VISIBLE_DEVICES:?run only through with_flexible_gpu.sh}"

guard_free_space() {
  local available_kib
  available_kib="$(df -Pk / | awk 'NR==2 {print $4}')"
  if (( available_kib < 8388608 )); then
    echo "refusing cache expansion below 8 GiB free" >&2
    exit 3
  fi
}

mkdir -p "${OUT}"
guard_free_space
"${ROOT}/.venv/bin/python" "${ROOT}/testbench/bin/check_env.py" \
  | tee "${OUT}/check_env.txt"

manifest="${OUT}/${VARIANT}.build.json"
"${ROOT}/.venv/bin/python" "${BUILDER}" \
  --variant "${VARIANT}" \
  --sglang-root "${SGLANG}" \
  --build-root "${CACHE}/torch_extensions/task13_cutlass" \
  --manifest "${manifest}" \
  --task11-terminal-commit "${TASK11_COMMIT}" \
  2>&1 | tee "${OUT}/${VARIANT}.build.log"

export TASK13_CUTLASS_MANIFEST="${manifest}"
correctness="${OUT}/${VARIANT}.correctness.json"
"${ROOT}/.venv/bin/python" "${PROFILE}/harness/validate_candidate.py" \
  --candidate "${CANDIDATE}" \
  --sglang-root "${SGLANG}" \
  --output "${correctness}" \
  2>&1 | tee "${OUT}/${VARIANT}.correctness.log"

topology="${OUT}/topology/${VARIANT}"
"${PROFILE}/harness/capture_binary_topology.sh" \
  "${manifest}" "${topology}"
"${ROOT}/.venv/bin/python" "${PROFILE}/harness/audit_binary_topology.py" \
  --topology-dir "${topology}" \
  --correctness "${correctness}" \
  --output "${OUT}/${VARIANT}.topology.json" \
  2>&1 | tee "${OUT}/${VARIANT}.topology.log"

guard_free_space
