#!/usr/bin/env bash
set -euo pipefail

KERNEL_HARNESS_ROOT=/home/qinhaiyan/glm52-goal-runs/15-indexer_wq_b_decode/kernel-harness
REPORT_DIR="${KERNEL_HARNESS_ROOT}/profile/indexer-wq-b-final-20260723/validation"
PYTHON="${KERNEL_HARNESS_ROOT}/.venv/bin/python"

mkdir -p "${REPORT_DIR}"
cd "${KERNEL_HARNESS_ROOT}"

export VENV="${KERNEL_HARNESS_ROOT}/.venv"
export SGLANG_ROOT=/home/qinhaiyan/glm52-goal-runs/15-indexer_wq_b_decode/sglang
export PYTHONDONTWRITEBYTECODE=1

date --iso-8601=seconds | tee "${REPORT_DIR}/started_at.txt"
"${PYTHON}" testbench/bin/check_env.py | tee "${REPORT_DIR}/check_env.txt"
python3 testbench/bin/verify_harness.py | tee "${REPORT_DIR}/verify_harness.txt"

export SGLANG_GLM52_OPT=0
serving_native/run.sh \
  indexer_fused_prepare_store_fp8_decode_m16_eager_dual_stream \
  --warmup 1 --repeat 2 \
  --output "${REPORT_DIR}/stock_region_m16.json" \
  >"${REPORT_DIR}/stock_region_m16.log" 2>&1
serving_native/run.sh \
  indexer_fused_prepare_store_fp8_decode_m32_eager_dual_stream \
  --warmup 1 --repeat 2 \
  --output "${REPORT_DIR}/stock_region_m32.json" \
  >"${REPORT_DIR}/stock_region_m32.log" 2>&1

# The archived M16 Triton experiment must remain reproducible and rejected by
# the production-region correctness oracle after the live SGLang hook is gone.
set +e
serving_native/run.sh \
  indexer_fused_prepare_store_fp8_decode_m16_eager_dual_stream \
  --candidate serving_native/candidates/indexer_wq_b_region_sglang.py \
  --warmup 0 --repeat 1 \
  >"${REPORT_DIR}/rejected_triton_m16.log" 2>&1
REJECTED_STATUS=$?
set -e
printf '%s\n' "${REJECTED_STATUS}" \
  >"${REPORT_DIR}/rejected_triton_m16.exit_status"
if [[ "${REJECTED_STATUS}" -eq 0 ]]; then
  echo "rejected Triton M16 unexpectedly passed the region oracle" >&2
  exit 1
fi

date --iso-8601=seconds | tee "${REPORT_DIR}/finished_at.txt"
