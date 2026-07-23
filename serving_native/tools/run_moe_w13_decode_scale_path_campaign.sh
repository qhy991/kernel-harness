#!/usr/bin/env bash
# Invoke this script as the direct child of with_all_gpus_lock.sh.
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 OUTPUT_DIR" >&2
  exit 64
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
SGLANG="$(cd "${ROOT}/../sglang" && pwd -P)"
PY="${ROOT}/.venv/bin/python"
RUNNER="${ROOT}/serving_native/run.sh"
GRAPH="${ROOT}/serving_native/tools/moe_w13_graph_replay_check.py"
SUMMARIZER="${ROOT}/serving_native/tools/summarize_moe_w13_decode_scale_path.py"
OUTPUT="$(realpath -m -- "$1")"
IDENTITY="${ROOT}/serving_native/candidates/reference.py"
DIRECT="${ROOT}/serving_native/candidates/moe_w13_direct_launch.py"
DIRECT_DEFAULT="${ROOT}/serving_native/candidates/moe_w13_direct_default_args.py"
REGISTRY="${ROOT}/serving_native/candidates/moe_w13_registry_integration.py"
REUSE="${ROOT}/serving_native/candidates/moe_w13_reuse_output_floor.py"

if [[ "${CUDA_VISIBLE_DEVICES:-}" != "0,1,2,3" ]]; then
  echo "campaign requires wrapper-provided CUDA_VISIBLE_DEVICES=0,1,2,3" >&2
  exit 64
fi
if [[ -e "${OUTPUT}" ]]; then
  echo "refusing to reuse campaign directory: ${OUTPUT}" >&2
  exit 64
fi
for path in "${PY}" "${RUNNER}" "${GRAPH}" "${SUMMARIZER}" \
  "${IDENTITY}" "${DIRECT}" "${DIRECT_DEFAULT}" "${REGISTRY}" "${REUSE}"; do
  if [[ ! -e "${path}" ]]; then
    echo "required campaign input is missing: ${path}" >&2
    exit 64
  fi
done

KH_HEAD="$(git -C "${ROOT}" rev-parse HEAD)"
KH_BRANCH="$(git -C "${ROOT}" branch --show-current)"
KH_STATUS="$(git -C "${ROOT}" status --short --untracked-files=all)"
SGLANG_HEAD="$(git -C "${SGLANG}" rev-parse HEAD)"
SGLANG_BRANCH="$(git -C "${SGLANG}" branch --show-current)"
SGLANG_STATUS="$(git -C "${SGLANG}" status --short --untracked-files=all)"

mkdir -p "${OUTPUT}/results" "${OUTPUT}/logs" "${OUTPUT}/commands"
MANIFEST="${OUTPUT}/manifest.tsv"
printf 'label\tstatus\tresult\tlog\tcommand\n' >"${MANIFEST}"

export SGLANG_ROOT="${SGLANG}"
export KERNEL_HARNESS_PYTHON="${PY}"
export PYTHONPATH="${SGLANG}/python:${ROOT}:${PYTHONPATH:-}"
export PYTHONNOUSERSITE=1
export SGLANG_GLM52_OPT=0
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
export SGLANG_GLM52_OPT_HIT_FILE="${OUTPUT}/glm52_opt_hits.json"

{
  echo "captured_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "kernel_harness_head=${KH_HEAD}"
  echo "kernel_harness_branch=${KH_BRANCH}"
  printf 'kernel_harness_pre_status:\n%s\n' "${KH_STATUS:-<clean>}"
  echo "sglang_head=${SGLANG_HEAD}"
  echo "sglang_branch=${SGLANG_BRANCH}"
  printf 'sglang_pre_status:\n%s\n' "${SGLANG_STATUS:-<clean>}"
  echo "cuda_visible_devices=${CUDA_VISIBLE_DEVICES}"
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
  "${PY}" --version
  sha256sum \
    "${ROOT}/serving_native/runner.py" \
    "${ROOT}/serving_native/workloads.py" \
    "${IDENTITY}" "${DIRECT}" "${DIRECT_DEFAULT}" "${REGISTRY}" "${REUSE}" \
    "${SGLANG}/python/sglang/srt/layers/deep_gemm_wrapper/entrypoint.py" \
    "${SGLANG}/python/sglang/srt/layers/moe/moe_runner/deep_gemm.py" \
    "${SGLANG}/python/sglang/srt/layers/moe/token_dispatcher/deepep.py"
  nvidia-smi \
    --query-gpu=index,uuid,name,pci.bus_id,driver_version,pstate,clocks.current.sm,clocks.current.memory,power.draw,temperature.gpu \
    --format=csv
  nvidia-smi topo -m
  "${PY}" "${ROOT}/testbench/bin/check_env.py"
} >"${OUTPUT}/provenance.log" 2>&1

# The outer process keeps all four physical GPUs reserved. The local
# production-ABI components intentionally use only logical/physical GPU 0.
export CUDA_VISIBLE_DEVICES=0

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

plan_tasks=(
  moe_w13_grouped_decode_m16
  moe_w13_grouped_decode_m32
  moe_w13_handoff_decode_m16
  moe_w13_handoff_decode_m32
  moe_compute_region_decode_m16
  moe_compute_region_decode_m32
)
current_source_tasks=(
  moe_w13_grouped_decode_m16_current_source_m5
  moe_w13_grouped_decode_m32_current_source_m9
  moe_w13_handoff_decode_m16_current_source_m5
  moe_w13_handoff_decode_m32_current_source_m9
  moe_compute_region_decode_m16_current_source_m5
  moe_compute_region_decode_m32_current_source_m9
)
handoff_tasks=(
  moe_w13_handoff_decode_m16
  moe_w13_handoff_decode_m32
)
direct_default_tasks=(
  moe_w13_grouped_decode_m16
  moe_w13_grouped_decode_m32
  moe_w13_handoff_decode_m16
  moe_w13_handoff_decode_m32
)

for trial in 1 2 3; do
  for task in "${plan_tasks[@]}"; do
    run_case identity "${task}" "${trial}" "${IDENTITY}"
    run_case direct "${task}" "${trial}" "${DIRECT}"
    run_case registry "${task}" "${trial}" "${REGISTRY}"
  done
  for task in "${handoff_tasks[@]}"; do
    run_case reuse "${task}" "${trial}" "${REUSE}"
  done
  for task in "${direct_default_tasks[@]}"; do
    run_case direct_default "${task}" "${trial}" "${DIRECT_DEFAULT}"
  done
  for task in "${current_source_tasks[@]}"; do
    run_case current_identity "${task}" "${trial}" "${IDENTITY}"
  done
done

registry_logs="$(find "${OUTPUT}/logs" -name 'registry__*.log' -type f | wc -l)"
registry_hits="$(rg -l 'glm52_opt HIT moe_masked:moe_gate_proj:decode:m(16|32)' \
  "${OUTPUT}/logs"/registry__*.log | wc -l)"
if [[ "${registry_logs}" -ne 18 || "${registry_hits}" -ne 18 ]]; then
  echo "registry reachability mismatch: logs=${registry_logs}, hits=${registry_hits}" >&2
  exit 2
fi

run_graph() {
  local arm="$1"
  local task="$2"
  local candidate="${3:-}"
  local label="graph__${arm}__${task}"
  local result="${OUTPUT}/results/${label}.json"
  local log="${OUTPUT}/logs/${label}.log"
  local command=("${PY}" "${GRAPH}" "${task}" --replays 5 --output "${result}")
  if [[ -n "${candidate}" ]]; then
    command+=(--candidate "${candidate}")
  fi
  printf '%q ' "${command[@]}" >"${OUTPUT}/commands/${label}.txt"
  printf '\n' >>"${OUTPUT}/commands/${label}.txt"
  "${command[@]}" >"${log}" 2>&1
  printf '%s\tPASS\t%s\t%s\t%s\n' \
    "${label}" "${result}" "${log}" "${OUTPUT}/commands/${label}.txt" \
    >>"${MANIFEST}"
}

for task in "${plan_tasks[@]}"; do
  run_graph stock "${task}"
  run_graph direct "${task}" "${DIRECT}"
  run_graph registry "${task}" "${REGISTRY}"
done
for task in "${handoff_tasks[@]}"; do
  run_graph reuse "${task}" "${REUSE}"
done

"${PY}" "${SUMMARIZER}" "${OUTPUT}" \
  >"${OUTPUT}/summarizer.log" 2>&1
find "${OUTPUT}" -type f ! -name SHA256SUMS -print0 \
  | sort -z | xargs -0 sha256sum >"${OUTPUT}/SHA256SUMS"
echo "campaign complete: ${OUTPUT}"
