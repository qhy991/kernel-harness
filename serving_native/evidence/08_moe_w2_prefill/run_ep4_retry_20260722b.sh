#!/usr/bin/env bash
set -euo pipefail

# Retry only the EP4 diagnostic that failed in the immutable `20260722a`
# campaign. Invoke this whole script once through with_all_gpus_lock.sh.
ROOT=/home/qinhaiyan/glm52-goal-runs/08-moe_w2_prefill/kernel-harness
SGLANG=/home/qinhaiyan/glm52-goal-runs/08-moe_w2_prefill/sglang
EVIDENCE=${ROOT}/serving_native/evidence/08_moe_w2_prefill
RETRY=${EVIDENCE}/ep4_retry_20260722b
MANIFEST=${RETRY}/manifest.txt

if [[ "${CUDA_VISIBLE_DEVICES:-}" != "0,1,2,3" ]]; then
  echo "invoke this script through with_all_gpus_lock.sh" >&2
  exit 64
fi
if [[ -e "${RETRY}" || -L "${RETRY}" ]]; then
  echo "refusing to overwrite EP4 retry evidence: ${RETRY}" >&2
  exit 64
fi

KH_HEAD=$(git -C "${ROOT}" rev-parse HEAD)
KH_STATUS=$(git -C "${ROOT}" status --short --untracked-files=all)
SGLANG_HEAD=$(git -C "${SGLANG}" rev-parse HEAD)
SGLANG_STATUS=$(git -C "${SGLANG}" status --short --untracked-files=all)
if [[ -n "${KH_STATUS}" || -n "${SGLANG_STATUS}" ]]; then
  printf 'Kernel-Harness must be clean before EP4 retry:\n%s\n' \
    "${KH_STATUS:-<clean>}" >&2
  printf 'SGLang must be clean before EP4 retry:\n%s\n' \
    "${SGLANG_STATUS:-<clean>}" >&2
  exit 64
fi

mkdir -p "${RETRY}"
exec 3>"${MANIFEST}"
manifest() { printf '%s\n' "$*" >&3; }
record_sha() {
  local label=$1
  local path=$2
  local digest
  digest=$(sha256sum "${path}")
  digest=${digest%% *}
  manifest "sha256.${label}=${digest}"
}

manifest "schema_version=1"
manifest "started_at_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
manifest "kernel_harness_head=${KH_HEAD}"
manifest "kernel_harness_status=clean"
manifest "sglang_head=${SGLANG_HEAD}"
manifest "sglang_status=clean"
manifest "cuda_visible_devices=${CUDA_VISIBLE_DEVICES}"
record_sha retry_script "${EVIDENCE}/run_ep4_retry_20260722b.sh"
record_sha ep4_script "${EVIDENCE}/run_ep4_diagnostics.sh"
record_sha runner "${ROOT}/serving_native/runner.py"
record_sha summary "${EVIDENCE}/summarize_ep4.py"
record_sha reference_candidate "${ROOT}/serving_native/candidates/reference.py"
record_sha sglang_wrapper \
  "${SGLANG}/python/sglang/srt/layers/deep_gemm_wrapper/entrypoint.py"
record_sha deepep_extension \
  "${SGLANG}/build/deepep-overlay-goal08/deep_ep_cpp.cpython-312-x86_64-linux-gnu.so"

failures=0
ep4_status=0
selftest_status=0
verify_status=0

echo "=== EP4 normal-DeepEP retry 20260722b ==="
EP4_EVIDENCE="${RETRY}" bash "${EVIDENCE}/run_ep4_diagnostics.sh" || ep4_status=$?
manifest "step.ep4.status=${ep4_status}"
manifest "step.ep4.log=${RETRY}/ep4_campaign.log"
if [[ ${ep4_status} -ne 0 ]]; then
  echo "EP4 retry failed with ${ep4_status}" >&2
  failures=$((failures + 1))
fi

echo "=== serving-native structural selftest ==="
env CUDA_VISIBLE_DEVICES= SGLANG_ROOT="${SGLANG}" \
  "${ROOT}/.venv/bin/python" "${ROOT}/serving_native/selftest.py" \
  >"${RETRY}/serving_native_selftest.log" 2>&1 || selftest_status=$?
manifest "step.serving_native_selftest.status=${selftest_status}"
manifest "step.serving_native_selftest.log=${RETRY}/serving_native_selftest.log"
if [[ ${selftest_status} -ne 0 ]]; then
  failures=$((failures + 1))
fi

echo "=== configured harness verifier ==="
cd "${ROOT}"
env CUDA_VISIBLE_DEVICES=0 VENV=.venv SGLANG_ROOT="${SGLANG}" \
  python3 testbench/bin/verify_harness.py \
  >"${RETRY}/verify_harness.log" 2>&1 || verify_status=$?
manifest "step.harness_verifier.status=${verify_status}"
manifest "step.harness_verifier.log=${RETRY}/verify_harness.log"
if [[ ${verify_status} -ne 0 ]]; then
  failures=$((failures + 1))
fi

manifest "failures=${failures}"
manifest "completed_at_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
if [[ ${failures} -ne 0 ]]; then
  manifest "final_status=2"
  exec 3>&-
  exit 2
fi
manifest "final_status=0"
exec 3>&-
exit 0
