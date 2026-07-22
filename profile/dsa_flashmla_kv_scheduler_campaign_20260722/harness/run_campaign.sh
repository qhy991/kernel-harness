#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
SGLANG_ROOT="${SGLANG_ROOT:-$(dirname "${ROOT}")/sglang}"
PY="${KERNEL_HARNESS_PYTHON:-${ROOT}/.venv/bin/python}"
CANDIDATE="${ROOT}/serving_native/candidates/dsa_flashmla_kv_sched_override.py"
REFERENCE="${ROOT}/serving_native/candidates/reference.py"
PROFILE_DRIVER="${ROOT}/serving_native/flashmla_kv_profile.py"
RUN_LABEL="${1:-$(date -u +%Y%m%dT%H%M%SZ)}"
CAMPAIGN_ROOT="${ROOT}/profile/dsa_flashmla_kv_scheduler_campaign_20260722"
OUT="${CAMPAIGN_ROOT}/runs/${RUN_LABEL}"

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" || "${CUDA_VISIBLE_DEVICES}" == *,* ]]; then
  echo "run this complete campaign through with_flexible_gpu.sh" >&2
  exit 64
fi
if [[ ! -x "${PY}" || ! -f "${CANDIDATE}" ]]; then
  echo "missing Python environment or scheduler candidate" >&2
  exit 3
fi
if [[ -e "${OUT}" ]]; then
  echo "refusing to overwrite immutable campaign output: ${OUT}" >&2
  exit 3
fi

mkdir -p "${OUT}/analysis" "${OUT}/baselines" "${OUT}/experiments" \
  "${OUT}/reports" "${OUT}/validation"
export SGLANG_ROOT
export PYTHONPATH="${SGLANG_ROOT}/python:${ROOT}:${PYTHONPATH:-}"
export SGLANG_GLM52_OPT=0
export PYTHONUNBUFFERED=1

{
  date -u --iso-8601=seconds
  echo "run_label=${RUN_LABEL}"
  echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
  echo "SGLANG_ROOT=${SGLANG_ROOT}"
  echo "SGLANG_GLM52_OPT=${SGLANG_GLM52_OPT}"
  echo "kernel_harness_head=$(git -C "${ROOT}" rev-parse HEAD)"
  echo "sglang_head=$(git -C "${SGLANG_ROOT}" rev-parse HEAD)"
  echo "candidate_sha256=$(sha256sum "${CANDIDATE}" | awk '{print $1}')"
  echo "runner_sha256=$(sha256sum "${ROOT}/serving_native/runner.py" | awk '{print $1}')"
  nvidia-smi -i "${CUDA_VISIBLE_DEVICES}" \
    --query-gpu=index,uuid,name,pstate,clocks.current.sm,clocks.current.memory,temperature.gpu,power.draw \
    --format=csv
  nvidia-smi topo -m
  git -C "${ROOT}" status --short
  git -C "${SGLANG_ROOT}" status --short
} >"${OUT}/environment.txt" 2>&1

"${PY}" "${ROOT}/testbench/bin/check_env.py" \
  >"${OUT}/check_env.stdout.txt" 2>"${OUT}/check_env.stderr.txt"

# Exact output/oracle and direct backend-method CUDA-graph checks.
"${PY}" "${ROOT}/serving_native/flashmla_kv_validate.py" \
  --task dsa_flashmla_kv_decode_m16 --invalid-indices --graph-repeat 100 \
  --output "${OUT}/validation/stock_m16.json" \
  >"${OUT}/validation/stock_m16.stdout.txt"
"${PY}" "${ROOT}/serving_native/flashmla_kv_validate.py" \
  --task dsa_flashmla_kv_decode_m32 --graph-repeat 100 \
  --output "${OUT}/validation/stock_m32.json" \
  >"${OUT}/validation/stock_m32.stdout.txt"

# Three ref-vs-ref paired controls per bucket establish the same-device noise.
for task in dsa_flashmla_kv_decode_m16 dsa_flashmla_kv_decode_m32; do
  short="${task##*_}"
  for run in 1 2 3; do
    "${ROOT}/serving_native/run.sh" "${task}" --candidate "${REFERENCE}" \
      --warmup 10 --repeat 100 \
      --output "${OUT}/baselines/${short}_identity_run${run}.json" \
      >"${OUT}/baselines/${short}_identity_run${run}.stdout.txt"
  done
done

# Source-guided bounded screen: one conservative partition count per bucket.
for spec in "m16:120" "m32:112"; do
  short="${spec%%:*}"
  parts="${spec##*:}"
  task="dsa_flashmla_kv_decode_${short}"
  export GLM52_FLASHMLA_NUM_SM_PARTS="${parts}"
  for run in 1 2 3; do
    "${ROOT}/serving_native/run.sh" "${task}" --candidate "${CANDIDATE}" \
      --warmup 10 --repeat 200 \
      --output "${OUT}/experiments/${short}_parts${parts}_run${run}.json" \
      >"${OUT}/experiments/${short}_parts${parts}_run${run}.stdout.txt"
  done
  "${PY}" "${ROOT}/serving_native/flashmla_kv_graph_ab.py" \
    --task "${task}" --candidate "${CANDIDATE}" --repeat 200 \
    --output "${OUT}/validation/${short}_parts${parts}_graph.json" \
    >"${OUT}/validation/${short}_parts${parts}_graph.stdout.txt"
done

profile_one() {
  local label="$1"
  local task="$2"
  local candidate="$3"
  local short="${task##*_}"
  local candidate_args=()
  if [[ -n "${candidate}" ]]; then
    candidate_args=(--candidate "${candidate}")
  fi

  nsys profile --trace=cuda,nvtx --capture-range=cudaProfilerApi \
    --capture-range-end=stop --output "${OUT}/reports/nsys_${label}_${short}" \
    "${PY}" "${PROFILE_DRIVER}" "${task}" --warmup 5 --iterations 20 \
      --label "${label}" "${candidate_args[@]}" \
      --output "${OUT}/analysis/nsys_driver_${label}_${short}.json" \
    >"${OUT}/analysis/nsys_driver_${label}_${short}.stdout.txt" \
    2>"${OUT}/analysis/nsys_driver_${label}_${short}.stderr.txt"

  for kernel in main combine; do
    if [[ "${kernel}" == "main" ]]; then
      kernel_regex='regex:.*flash_fwd_splitkv_mla_fp8_sparse_kernel.*'
    else
      kernel_regex='regex:.*flash_fwd_mla_combine_kernel.*'
    fi
    ncu --target-processes all --profile-from-start off --set full \
      --kernel-name-base demangled --kernel-name "${kernel_regex}" \
      --launch-count 1 --export "${OUT}/reports/ncu_${label}_${short}_${kernel}" \
      "${PY}" "${PROFILE_DRIVER}" "${task}" --warmup 3 --iterations 1 \
        --label "${label}" "${candidate_args[@]}" \
        --output "${OUT}/analysis/ncu_driver_${label}_${short}_${kernel}.json" \
      >"${OUT}/analysis/ncu_${label}_${short}_${kernel}.stdout.txt" \
      2>"${OUT}/analysis/ncu_${label}_${short}_${kernel}.stderr.txt"
  done
}

unset GLM52_FLASHMLA_NUM_SM_PARTS
profile_one stock dsa_flashmla_kv_decode_m16 ""
profile_one stock dsa_flashmla_kv_decode_m32 ""
export GLM52_FLASHMLA_NUM_SM_PARTS=120
profile_one parts120 dsa_flashmla_kv_decode_m16 "${CANDIDATE}"
export GLM52_FLASHMLA_NUM_SM_PARTS=112
profile_one parts112 dsa_flashmla_kv_decode_m32 "${CANDIDATE}"

for report in "${OUT}"/reports/nsys_*.nsys-rep; do
  name="$(basename "${report}" .nsys-rep)"
  nsys stats --report cuda_gpu_kern_sum,cuda_kern_exec_trace \
    --format csv --output "${OUT}/analysis/${name}" "${report}" \
    >"${OUT}/analysis/${name}_stats.stdout.txt" \
    2>"${OUT}/analysis/${name}_stats.stderr.txt"
done

extension_path="$(${PY} - <<'PY'
from pathlib import Path
import sgl_kernel
import sgl_kernel.flash_mla
print(Path(sgl_kernel.flashmla_ops.__file__).resolve())
PY
)"
cuobjdump --dump-resource-usage "${extension_path}" \
  >"${OUT}/analysis/flashmla_resource_usage.txt" 2>&1
sha256sum "${extension_path}" >"${OUT}/analysis/flashmla_extension.sha256"

date -u --iso-8601=seconds >"${OUT}/campaign.complete"
echo "campaign complete: ${OUT}"
