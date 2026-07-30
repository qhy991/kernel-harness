#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/qinhaiyan/glm52-v2-goal-runs/worktrees/13-indexer-wk-weights-prefill/kernel-harness
SGLANG=/home/qinhaiyan/glm52-v2-goal-runs/worktrees/13-indexer-wk-weights-prefill/sglang
CACHE=/home/qinhaiyan/glm52-v2-goal-runs/cache/13-indexer_wk_weights_prefill
PROFILE="${ROOT}/profile/indexer-wk-weights-prefill-persistent-20260730"
BUILDER="${PROFILE}/candidates/cutlass_bf16/build_variant.py"
CANDIDATE="${PROFILE}/candidates/cutlass_bf16_candidate.py"
TASK11_COMMIT="${1:?usage: run_build_portfolio.sh TASK11_TERMINAL_COMMIT OUTPUT_DIR}"
OUT="${2:?usage: run_build_portfolio.sh TASK11_TERMINAL_COMMIT OUTPUT_DIR}"

: "${CUDA_VISIBLE_DEVICES:?run only through with_flexible_gpu.sh}"
if [[ ! "${TASK11_COMMIT}" =~ ^[0-9a-f]{40}$ ]]; then
  echo "Task 11 terminal commit must be full lowercase hex" >&2
  exit 3
fi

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

# A0 is the same-source identity control.  It must remain a forced non-win
# even if timing noise happens to favor one arm.
for lane in leaf region; do
  if [[ "${lane}" == leaf ]]; then
    task=indexer_wk_weights_prefill_m4096
  else
    task=indexer_fused_prepare_store_prefill_m4096_eager_dual_stream
  fi
  "${ROOT}/.venv/bin/python" "${ROOT}/serving_native/runner.py" \
    --task "${task}" \
    --execution-mode eager \
    --warmup 5 \
    --repeat 50 \
    --series 3 \
    --output "${OUT}/a0_identity_${lane}.result.json" \
    | tee "${OUT}/a0_identity_${lane}.runner.log"
  "${ROOT}/.venv/bin/python" "${ROOT}/serving_native/audit_result.py" \
    --json "${OUT}/a0_identity_${lane}.result.json" \
    | tee "${OUT}/a0_identity_${lane}.audit.json"
done
set +e
"${ROOT}/.venv/bin/python" "${PROFILE}/harness/audit_four_estimators.py" \
  "${OUT}/a0_identity_leaf.result.json" \
  "${OUT}/a0_identity_region.result.json" \
  --threshold 1.03 \
  --output "${OUT}/a0_identity_four_estimators.json" \
  >"${OUT}/a0_identity_four_estimators.log" 2>&1
a0_estimator_rc="$?"
set -e
printf 'a0_identity four_estimator_rc=%s (forced non-win control)\n' \
  "${a0_estimator_rc}" | tee "${OUT}/portfolio_status.txt"

for variant in task11_adapted_128x32 persistent_clc_128x32; do
  guard_free_space
  manifest="${OUT}/${variant}.build.json"
  build_root="${CACHE}/torch_extensions/task13_cutlass"
  "${ROOT}/.venv/bin/python" "${BUILDER}" \
    --variant "${variant}" \
    --sglang-root "${SGLANG}" \
    --build-root "${build_root}" \
    --manifest "${manifest}" \
    --task11-terminal-commit "${TASK11_COMMIT}" \
    2>&1 | tee "${OUT}/${variant}.build.log"

  export TASK13_CUTLASS_MANIFEST="${manifest}"
  correctness="${OUT}/${variant}.correctness.json"
  set +e
  "${ROOT}/.venv/bin/python" "${PROFILE}/harness/validate_candidate.py" \
    --candidate "${CANDIDATE}" \
    --sglang-root "${SGLANG}" \
    --output "${correctness}" \
    2>&1 | tee "${OUT}/${variant}.correctness.log"
  correctness_rc="${PIPESTATUS[0]}"
  set -e
  if [[ ! -s "${correctness}" ]]; then
    echo "${variant}: validation produced no result artifact" >&2
    exit 3
  fi

  topology="${OUT}/topology/${variant}"
  "${PROFILE}/harness/capture_binary_topology.sh" \
    "${manifest}" "${topology}"
  set +e
  "${ROOT}/.venv/bin/python" "${PROFILE}/harness/audit_binary_topology.py" \
    --topology-dir "${topology}" \
    --correctness "${correctness}" \
    --output "${OUT}/${variant}.topology.json" \
    2>&1 | tee "${OUT}/${variant}.topology.log"
  topology_rc="${PIPESTATUS[0]}"
  set -e
  printf '%s correctness_rc=%s topology_rc=%s\n' \
    "${variant}" "${correctness_rc}" "${topology_rc}" \
    | tee -a "${OUT}/portfolio_status.txt"
done

guard_free_space
