#!/usr/bin/env bash
set -uo pipefail

# Invoke exactly once through with_all_gpus_lock.sh. Child scripts deliberately
# inherit the wrapper's lock FDs and initial CUDA_VISIBLE_DEVICES=0,1,2,3.
ROOT=/home/qinhaiyan/glm52-goal-runs/08-moe_w2_prefill/kernel-harness
EVIDENCE=${ROOT}/serving_native/evidence/08_moe_w2_prefill
SGLANG=/home/qinhaiyan/glm52-goal-runs/08-moe_w2_prefill/sglang

if [[ "${CUDA_VISIBLE_DEVICES:-}" != "0,1,2,3" ]]; then
  echo "invoke this script through with_all_gpus_lock.sh" >&2
  exit 64
fi
cd "${ROOT}"

failures=0
component_status=0

echo "=== paired W2 component campaign ==="
bash "${EVIDENCE}/run_component_sweep.sh" || component_status=$?
if [[ ${component_status} -ne 0 ]]; then
  echo "component campaign failed with ${component_status}; skipping PSUM profiling" >&2
  failures=$((failures + 1))
else
  echo "=== paired Nsight Systems and stock-vs-PSUM Nsight Compute ==="
  if ! bash "${EVIDENCE}/run_profile_collection.sh"; then
    echo "profile collection failed" >&2
    failures=$((failures + 1))
  fi
fi

echo "=== EP4-only normal DeepEP diagnostics ==="
if ! bash "${EVIDENCE}/run_ep4_diagnostics.sh"; then
  echo "EP4 diagnostic campaign failed" >&2
  failures=$((failures + 1))
fi

echo "=== configured harness verifier ==="
if ! env \
  CUDA_VISIBLE_DEVICES=0 \
  VENV=.venv \
  SGLANG_ROOT="${SGLANG}" \
  python3 testbench/bin/verify_harness.py \
  2>&1 | tee "${EVIDENCE}/verify_harness.log"; then
  echo "harness verifier failed" >&2
  failures=$((failures + 1))
fi

echo "locked campaign failures: ${failures}"
if [[ ${failures} -ne 0 ]]; then
  exit 2
fi
