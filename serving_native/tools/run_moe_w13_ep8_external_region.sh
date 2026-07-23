#!/usr/bin/env bash
# External eight-B200 diagnostic only; it is not the server acceptance gate.
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "usage: $0 OUTPUT_DIR [DEEPEP_OVERLAY]" >&2
  exit 64
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
SGLANG="$(cd "${ROOT}/../sglang" && pwd -P)"
PY="${ROOT}/.venv/bin/python"
RUNNER="${ROOT}/serving_native/run.sh"
SUMMARIZER="${ROOT}/serving_native/tools/summarize_moe_w13_ep8_external.py"
OUTPUT="$(realpath -m -- "$1")"
OVERLAY="${2:-}"
IDENTITY="${ROOT}/serving_native/candidates/reference.py"
REGISTRY="${ROOT}/serving_native/candidates/moe_w13_registry_integration.py"

IFS=',' read -r -a visible <<<"${CUDA_VISIBLE_DEVICES:-}"
if [[ ${#visible[@]} -ne 8 ]]; then
  echo "external EP8 diagnostic requires exactly eight visible GPUs" >&2
  exit 64
fi
if [[ -e "${OUTPUT}" ]]; then
  echo "refusing to reuse external EP8 directory: ${OUTPUT}" >&2
  exit 64
fi
if [[ -n "${OVERLAY}" ]]; then
  OVERLAY="$(realpath -m -- "${OVERLAY}")"
  if [[ ! -f "${OVERLAY}/deep_ep/__init__.py" ]]; then
    echo "DeepEP overlay is missing: ${OVERLAY}" >&2
    exit 64
  fi
fi
for path in "${PY}" "${RUNNER}" "${SUMMARIZER}" "${IDENTITY}" "${REGISTRY}"; do
  if [[ ! -e "${path}" ]]; then
    echo "required external EP8 input is missing: ${path}" >&2
    exit 64
  fi
done

mkdir -p "${OUTPUT}/results" "${OUTPUT}/logs" "${OUTPUT}/commands"
MANIFEST="${OUTPUT}/manifest.tsv"
printf 'label\tstatus\tresult\tlog\tcommand\n' >"${MANIFEST}"

export SGLANG_ROOT="${SGLANG}"
export KERNEL_HARNESS_PYTHON="${PY}"
if [[ -n "${OVERLAY}" ]]; then
  export PYTHONPATH="${OVERLAY}:${SGLANG}/python:${ROOT}:${PYTHONPATH:-}"
else
  export PYTHONPATH="${SGLANG}/python:${ROOT}:${PYTHONPATH:-}"
fi
export PYTHONNOUSERSITE=1
export SGLANG_GLM52_OPT=0
export SGLANG_GLM52_OPT_HIT_FILE="${OUTPUT}/glm52_opt_hits.json"
export SGLANG_DEEPGEMM_PDL=1
export SGLANG_ENABLE_JIT_DEEPGEMM=1
export SGLANG_JIT_DEEPGEMM_PRECOMPILE=0
export SGLANG_JIT_DEEPGEMM_FAST_WARMUP=0
export SGLANG_OPT_USE_JIT_EP_ACTIVATION=1
export SGLANG_MASKED_GEMM_FAST_ACT=0
export SGLANG_OPT_FIX_MEGA_MOE_MEMORY=0
export SGLANG_OPT_SWIGLU_CLAMP_FUSION=1
export SGLANG_BLACKWELL_OVERLAP_SHARED_EXPERTS_OUTSIDE_SBO=0
export SGLANG_DEEPGEMM_ON_H20=0
export SGLANG_DEEPEP_BF16_DISPATCH=0
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=128

{
  echo "captured_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "scope=external_ep8_lower_level_eager_not_server_acceptance"
  echo "kernel_harness_head=$(git -C "${ROOT}" rev-parse HEAD)"
  printf 'kernel_harness_status:\n%s\n' \
    "$(git -C "${ROOT}" status --short --untracked-files=all)"
  echo "sglang_head=$(git -C "${SGLANG}" rev-parse HEAD)"
  printf 'sglang_status:\n%s\n' \
    "$(git -C "${SGLANG}" status --short --untracked-files=all)"
  echo "cuda_visible_devices=${CUDA_VISIBLE_DEVICES}"
  echo "deepep_overlay=${OVERLAY:-<environment>}"
  for env_path in \
    "${SGLANG_GLM52_ENV_FILE:-}" \
    "/home/ubuntu/wwxq/cache/sglang/glm52_opt.env" \
    "${SGLANG}/glm52_opt/runtime.env"; do
    if [[ -z "${env_path}" ]]; then
      continue
    fi
    if [[ -f "${env_path}" ]]; then
      echo "glm52_env_source=present:${env_path}"
      sha256sum "${env_path}"
    else
      echo "glm52_env_source=absent:${env_path}"
    fi
  done
  sha256sum "${IDENTITY}" "${REGISTRY}" \
    "${ROOT}/serving_native/runner.py" \
    "${ROOT}/serving_native/workloads.py"
  nvidia-smi \
    --query-gpu=index,uuid,name,pci.bus_id,driver_version \
    --format=csv
  nvidia-smi topo -m
  "${PY}" "${ROOT}/testbench/bin/check_env.py"
} >"${OUTPUT}/provenance.log" 2>&1

run_case() {
  local arm="$1"
  local task="$2"
  local trial="$3"
  local candidate="$4"
  local label="${arm}__${task}__trial${trial}"
  local result="${OUTPUT}/results/${label}.json"
  local log="${OUTPUT}/logs/${label}.log"
  local command="${OUTPUT}/commands/${label}.txt"
  printf '%q ' "${RUNNER}" "${task}" --candidate "${candidate}" \
    --warmup 3 --repeat 10 --output "${result}" >"${command}"
  printf '\n' >>"${command}"
  "${RUNNER}" "${task}" --candidate "${candidate}" \
    --warmup 3 --repeat 10 --output "${result}" >"${log}" 2>&1
  printf '%s\tPASS\t%s\t%s\t%s\n' \
    "${label}" "${result}" "${log}" "${command}" >>"${MANIFEST}"
}

tasks=(
  deepep_ll_moe_region_decode_m16_current_source_m5
  deepep_ll_moe_region_decode_m32_current_source_m9
)
for trial in 1 2 3; do
  for task in "${tasks[@]}"; do
    run_case identity "${task}" "${trial}" "${IDENTITY}"
    run_case registry "${task}" "${trial}" "${REGISTRY}"
  done
done

registry_logs="$(find "${OUTPUT}/logs" -name 'registry__*.log' -type f | wc -l)"
registry_hits="$(rg -l 'glm52_opt HIT moe_masked:moe_gate_proj:decode:m(16|32)' \
  "${OUTPUT}/logs"/registry__*.log | wc -l)"
if [[ "${registry_logs}" -ne 6 || "${registry_hits}" -ne 6 ]]; then
  echo "EP8 registry reachability mismatch: logs=${registry_logs}, hits=${registry_hits}" >&2
  exit 2
fi

"${PY}" "${SUMMARIZER}" "${OUTPUT}" >"${OUTPUT}/summarizer.log" 2>&1
find "${OUTPUT}" -type f ! -name SHA256SUMS -print0 \
  | sort -z | xargs -0 sha256sum >"${OUTPUT}/SHA256SUMS"
echo "external EP8 lower-level campaign complete: ${OUTPUT}"
