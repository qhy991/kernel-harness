#!/usr/bin/env bash
# Invoke this script as the direct child of with_all_gpus_lock.sh.
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "usage: $0 OUTPUT_DIR [STOCK_DEEPEP_OVERLAY]" >&2
  exit 64
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
SGLANG="$(cd "${ROOT}/../sglang" && pwd -P)"
PY="${ROOT}/.venv/bin/python"
RUNNER="${ROOT}/serving_native/run.sh"
SUMMARIZER="${ROOT}/serving_native/tools/summarize_moe_w13_ep4.py"
OUTPUT="$(realpath -m -- "$1")"
OVERLAY="$(realpath -m -- "${2:-/home/qinhaiyan/glm52-goal-runs/06-moe_w2_decode_pack_launch/sglang/build/deepep-overlay}")"
IDENTITY="${ROOT}/serving_native/candidates/reference.py"
DIRECT="${ROOT}/serving_native/candidates/moe_w13_direct_launch.py"
REGISTRY="${ROOT}/serving_native/candidates/moe_w13_registry_integration.py"
EXPECTED_SHA="3e857a1c88023e3a459d4848d20008f93a7766e86934b349420b836070abedb0"

if [[ "${CUDA_VISIBLE_DEVICES:-}" != "0,1,2,3" ]]; then
  echo "EP4 diagnostic requires wrapper-provided CUDA_VISIBLE_DEVICES=0,1,2,3" >&2
  exit 64
fi
if ! command -v nsys >/dev/null 2>&1; then
  echo "EP4 diagnostic requires Nsight Systems" >&2
  exit 64
fi
if [[ -e "${OUTPUT}" ]]; then
  echo "refusing to reuse EP4 directory: ${OUTPUT}" >&2
  exit 64
fi
if [[ ! -f "${OVERLAY}/deep_ep/__init__.py" ]]; then
  echo "stock DeepEP overlay is missing: ${OVERLAY}" >&2
  exit 64
fi
shopt -s nullglob
extensions=("${OVERLAY}"/deep_ep_cpp*.so)
shopt -u nullglob
if [[ ${#extensions[@]} -ne 1 ]]; then
  echo "expected exactly one DeepEP extension in ${OVERLAY}" >&2
  exit 64
fi
actual_sha="$(sha256sum "${extensions[0]}" | awk '{print $1}')"
if [[ "${actual_sha}" != "${EXPECTED_SHA}" ]]; then
  echo "stock DeepEP extension hash mismatch: ${actual_sha}" >&2
  exit 64
fi

KH_HEAD="$(git -C "${ROOT}" rev-parse HEAD)"
KH_STATUS="$(git -C "${ROOT}" status --short --untracked-files=all)"
SGLANG_HEAD="$(git -C "${SGLANG}" rev-parse HEAD)"
SGLANG_STATUS="$(git -C "${SGLANG}" status --short --untracked-files=all)"
mkdir -p \
  "${OUTPUT}/results" "${OUTPUT}/logs" "${OUTPUT}/commands" \
  "${OUTPUT}/profiles"/{analysis,harness,logs,reports}
MANIFEST="${OUTPUT}/manifest.tsv"
printf 'label\tstatus\tresult\tlog\tcommand\n' >"${MANIFEST}"

export SGLANG_ROOT="${SGLANG}"
export KERNEL_HARNESS_PYTHON="${PY}"
export PYTHONPATH="${OVERLAY}:${SGLANG}/python:${ROOT}:${PYTHONPATH:-}"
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
export SGLANG_DEEPEP_BF16_DISPATCH=0
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=128

{
  echo "captured_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "scope=diagnostic_ep4_not_production"
  echo "kernel_harness_head=${KH_HEAD}"
  printf 'kernel_harness_pre_status:\n%s\n' "${KH_STATUS:-<clean>}"
  echo "sglang_head=${SGLANG_HEAD}"
  printf 'sglang_pre_status:\n%s\n' "${SGLANG_STATUS:-<clean>}"
  echo "stock_deepep_overlay=${OVERLAY}"
  echo "stock_deepep_extension=${extensions[0]}"
  echo "stock_deepep_extension_sha256=${actual_sha}"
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
  nvidia-smi topo -m
  nvidia-smi \
    --query-gpu=index,uuid,name,pci.bus_id,driver_version,pstate,clocks.current.sm,clocks.current.memory \
    --format=csv
  "${PY}" "${ROOT}/testbench/bin/check_env.py"
  nsys --version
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

component_tasks=(
  ep4_deepep_ll_dispatch_decode_m16
  ep4_deepep_ll_dispatch_decode_m32
  ep4_deepep_ll_combine_decode_m16
  ep4_deepep_ll_combine_decode_m32
)
region_tasks=(
  ep4_deepep_ll_moe_region_decode_m16
  ep4_deepep_ll_moe_region_decode_m32
)

for trial in 1 2 3; do
  for task in "${component_tasks[@]}"; do
    run_case identity "${task}" "${trial}" "${IDENTITY}"
  done
  for task in "${region_tasks[@]}"; do
    run_case identity "${task}" "${trial}" "${IDENTITY}"
    run_case direct "${task}" "${trial}" "${DIRECT}"
    run_case registry "${task}" "${trial}" "${REGISTRY}"
  done
done

registry_logs="$(find "${OUTPUT}/logs" -name 'registry__*.log' -type f | wc -l)"
registry_hits="$(rg -l 'glm52_opt HIT moe_masked:moe_gate_proj:decode:m(16|32)' \
  "${OUTPUT}/logs"/registry__*.log | wc -l)"
if [[ "${registry_logs}" -ne 6 || "${registry_hits}" -ne 6 ]]; then
  echo "EP4 registry reachability mismatch: logs=${registry_logs}, hits=${registry_hits}" >&2
  exit 2
fi

"${PY}" "${SUMMARIZER}" "${OUTPUT}" >"${OUTPUT}/summarizer.log" 2>&1

# Preserve one eager dispatch-to-combine timeline per bucket. Each report
# contains interleaved stock/direct windows and all four ranks. These profiles
# are structural diagnostics only; the 30-pair JSON campaign above remains the
# latency authority, and neither profile reproduces production overlap/graph
# replay or EP8.
profile_temp="$(mktemp -d)"
trap 'rm -rf -- "${profile_temp}"' EXIT
for bucket in m16 m32; do
  task="ep4_deepep_ll_moe_region_decode_${bucket}"
  base="direct_${bucket}"
  report="${OUTPUT}/profiles/reports/${base}"
  nsys profile \
    --trace=cuda,nvtx,osrt,nccl \
    --sample=none \
    --cpuctxsw=none \
    --cuda-event-trace=true \
    --stats=false \
    --force-overwrite=false \
    --output="${report}" \
    "${RUNNER}" "${task}" --candidate "${DIRECT}" \
    --warmup 1 --repeat 1 \
    --output "${OUTPUT}/profiles/harness/${base}.json" \
    >"${OUTPUT}/profiles/logs/${base}.log" 2>&1
  test -s "${report}.nsys-rep"
  sqlite="${profile_temp}/${base}.sqlite"
  nsys stats --sqlite="${sqlite}" --force-export=true \
    --report=cuda_gpu_kern_sum:mangled --format=csv \
    "${report}.nsys-rep" \
    >"${OUTPUT}/profiles/analysis/${base}_cuda_gpu_kern_sum.csv"
  nsys stats --sqlite="${sqlite}" \
    --report=cuda_api_sum --format=csv \
    "${report}.nsys-rep" \
    >"${OUTPUT}/profiles/analysis/${base}_cuda_api_sum.csv"
  nsys stats --sqlite="${sqlite}" \
    --report=nvtx_gpu_proj_trace --format=csv \
    "${report}.nsys-rep" \
    >"${OUTPUT}/profiles/analysis/${base}_nvtx_gpu_proj_trace.csv"
  nsys stats --sqlite="${sqlite}" \
    --report=nvtx_kern_sum:mangled --format=csv \
    "${report}.nsys-rep" \
    >"${OUTPUT}/profiles/analysis/${base}_nvtx_kern_sum.csv"
  nsys stats --sqlite="${sqlite}" \
    --report=nvtx_pushpop_trace --format=csv \
    "${report}.nsys-rep" \
    >"${OUTPUT}/profiles/analysis/${base}_nvtx_pushpop_trace.csv"
done
test "$(find "${OUTPUT}/profiles/reports" -name '*.nsys-rep' -type f | wc -l)" -eq 2

find "${OUTPUT}" -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum \
  >"${OUTPUT}/SHA256SUMS"
echo "EP4 diagnostic complete: ${OUTPUT}"
