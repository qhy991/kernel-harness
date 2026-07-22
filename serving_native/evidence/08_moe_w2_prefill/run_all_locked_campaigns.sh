#!/usr/bin/env bash
set -euo pipefail

# Invoke exactly once through with_all_gpus_lock.sh. Child scripts deliberately
# inherit the wrapper's lock FDs and initial CUDA_VISIBLE_DEVICES=0,1,2,3.
ROOT=/home/qinhaiyan/glm52-goal-runs/08-moe_w2_prefill/kernel-harness
EVIDENCE=${ROOT}/serving_native/evidence/08_moe_w2_prefill
SGLANG=/home/qinhaiyan/glm52-goal-runs/08-moe_w2_prefill/sglang
PAIR=${ROOT}/profile/moe-w2-prefill-paired-nsys-20260722a
STOCK=${ROOT}/profile/moe-w2-prefill-stock-ncu-20260722a
PSUM=${ROOT}/profile/moe-w2-prefill-psum-ncu-20260722a
COMPARE=${ROOT}/profile/moe-w2-prefill-psum-vs-stock-20260722a
MANIFEST=${EVIDENCE}/locked_campaign_manifest.txt
COMPONENT_LOG=${EVIDENCE}/component_sweep.log
PROFILE_LOG=${EVIDENCE}/profile_collection_20260722a.log
EP4_LOG=${EVIDENCE}/ep4_campaign.log
SELFTEST_LOG=${EVIDENCE}/serving_native_selftest.log
VERIFY_LOG=${EVIDENCE}/verify_harness.log

if [[ "${CUDA_VISIBLE_DEVICES:-}" != "0,1,2,3" ]]; then
  echo "invoke this script through with_all_gpus_lock.sh" >&2
  exit 64
fi
cd "${ROOT}"

# Refuse every canonical output up front. A failed or completed attempt is
# immutable evidence; retry it under a new campaign suffix instead of mixing or
# overwriting rows from separate locked sessions.
artifacts=(
  "${MANIFEST}"
  "${COMPONENT_LOG}"
  "${EVIDENCE}/baselines"
  "${EVIDENCE}/experiments"
  "${PROFILE_LOG}"
  "${PAIR}"
  "${STOCK}"
  "${PSUM}"
  "${COMPARE}"
  "${EP4_LOG}"
  "${EVIDENCE}/ep4_deepep_import_identity.txt"
  "${EVIDENCE}/ep4_gpu_identity.txt"
  "${EVIDENCE}/ep4"
  "${SELFTEST_LOG}"
  "${VERIFY_LOG}"
)
for artifact in "${artifacts[@]}"; do
  if [[ -e "${artifact}" || -L "${artifact}" ]]; then
    echo "refusing to overwrite campaign artifact: ${artifact}" >&2
    exit 64
  fi
done

KH_HEAD=$(git -C "${ROOT}" rev-parse HEAD)
KH_STATUS=$(git -C "${ROOT}" status --short --untracked-files=all)
SGLANG_HEAD=$(git -C "${SGLANG}" rev-parse HEAD)
SGLANG_STATUS=$(git -C "${SGLANG}" status --short --untracked-files=all)
if [[ -n "${KH_STATUS}" || -n "${SGLANG_STATUS}" ]]; then
  printf 'Kernel-Harness must be clean before the campaign:\n%s\n' \
    "${KH_STATUS:-<clean>}" >&2
  printf 'SGLang must be clean before the campaign:\n%s\n' \
    "${SGLANG_STATUS:-<clean>}" >&2
  exit 64
fi

exec 3>"${MANIFEST}"
manifest() {
  printf '%s\n' "$*" >&3
}
record_sha() {
  local label=$1
  local path=$2
  local digest
  digest=$(sha256sum "${path}")
  digest=${digest%% *}
  manifest "sha256.${label}=${digest}"
}
record_step() {
  local name=$1
  local status=$2
  local log=$3
  manifest "step.${name}.status=${status}"
  manifest "step.${name}.log=${log}"
}

manifest "schema_version=1"
manifest "started_at_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
manifest "kernel_harness_head=${KH_HEAD}"
manifest "kernel_harness_status=clean"
manifest "sglang_head=${SGLANG_HEAD}"
manifest "sglang_status=clean"
manifest "cuda_visible_devices=${CUDA_VISIBLE_DEVICES}"
record_sha run_all "${EVIDENCE}/run_all_locked_campaigns.sh"
record_sha component_script "${EVIDENCE}/run_component_sweep.sh"
record_sha profile_script "${EVIDENCE}/run_profile_collection.sh"
record_sha ep4_script "${EVIDENCE}/run_ep4_diagnostics.sh"
record_sha runner "${ROOT}/serving_native/runner.py"
record_sha reference_candidate "${ROOT}/serving_native/candidates/reference.py"
record_sha psum_helper "${ROOT}/serving_native/candidates/_moe_w2_contig_psum.py"
record_sha psum_candidate "${ROOT}/serving_native/candidates/moe_w2_contig_psum.py"
record_sha psum_expected_none \
  "${ROOT}/serving_native/candidates/moe_w2_contig_psum_expected_none.py"
record_sha psum_zero_padding \
  "${ROOT}/serving_native/candidates/moe_w2_contig_psum_zero_padding.py"
record_sha psum_mnk "${ROOT}/serving_native/candidates/moe_w2_contig_psum_mnk.py"
record_sha component_summary "${EVIDENCE}/summarize_component.py"
record_sha ep4_summary "${EVIDENCE}/summarize_ep4.py"
record_sha serving_native_selftest "${ROOT}/serving_native/selftest.py"
record_sha harness_verifier "${ROOT}/testbench/bin/verify_harness.py"
record_sha sglang_wrapper \
  "${SGLANG}/python/sglang/srt/layers/deep_gemm_wrapper/entrypoint.py"

failures=0
component_status=0
profile_status=skipped_component_failure
ep4_status=0
selftest_status=0
verify_status=0

echo "=== paired W2 component campaign ==="
bash "${EVIDENCE}/run_component_sweep.sh" || component_status=$?
record_step component "${component_status}" "${COMPONENT_LOG}"
if [[ ${component_status} -ne 0 ]]; then
  echo "component campaign failed with ${component_status}; skipping PSUM profiling" >&2
  failures=$((failures + 1))
  record_step profile "${profile_status}" "${PROFILE_LOG}"
else
  echo "=== paired Nsight Systems and stock-vs-PSUM Nsight Compute ==="
  profile_status=0
  bash "${EVIDENCE}/run_profile_collection.sh" || profile_status=$?
  record_step profile "${profile_status}" "${PROFILE_LOG}"
  if [[ ${profile_status} -ne 0 ]]; then
    echo "profile collection failed with ${profile_status}" >&2
    failures=$((failures + 1))
  fi
fi

echo "=== EP4-only normal DeepEP diagnostics ==="
bash "${EVIDENCE}/run_ep4_diagnostics.sh" || ep4_status=$?
record_step ep4 "${ep4_status}" "${EP4_LOG}"
if [[ ${ep4_status} -ne 0 ]]; then
  echo "EP4 diagnostic campaign failed with ${ep4_status}" >&2
  failures=$((failures + 1))
fi

echo "=== serving-native structural selftest ==="
env \
  CUDA_VISIBLE_DEVICES= \
  SGLANG_ROOT="${SGLANG}" \
  .venv/bin/python serving_native/selftest.py \
  >"${SELFTEST_LOG}" 2>&1 || selftest_status=$?
record_step serving_native_selftest "${selftest_status}" "${SELFTEST_LOG}"
if [[ ${selftest_status} -ne 0 ]]; then
  echo "serving-native selftest failed with ${selftest_status}" >&2
  failures=$((failures + 1))
fi

echo "=== configured harness verifier ==="
env \
  CUDA_VISIBLE_DEVICES=0 \
  VENV=.venv \
  SGLANG_ROOT="${SGLANG}" \
  python3 testbench/bin/verify_harness.py \
  >"${VERIFY_LOG}" 2>&1 || verify_status=$?
record_step harness_verifier "${verify_status}" "${VERIFY_LOG}"
if [[ ${verify_status} -ne 0 ]]; then
  echo "harness verifier failed with ${verify_status}" >&2
  failures=$((failures + 1))
fi

echo "locked campaign failures: ${failures}"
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
