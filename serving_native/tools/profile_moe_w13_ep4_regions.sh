#!/usr/bin/env bash
# Invoke this script as the direct child of with_all_gpus_lock.sh. It can
# profile a completed EP4 campaign after a post-processing-only failure.
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "usage: $0 CAMPAIGN_DIR [STOCK_DEEPEP_OVERLAY]" >&2
  exit 64
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
SGLANG="$(cd "${ROOT}/../sglang" && pwd -P)"
PY="${ROOT}/.venv/bin/python"
RUNNER="${ROOT}/serving_native/run.sh"
OUTPUT="$(realpath -m -- "$1")"
OVERLAY="$(realpath -m -- "${2:-/home/qinhaiyan/glm52-goal-runs/06-moe_w2_decode_pack_launch/sglang/build/deepep-overlay}")"
DIRECT="${ROOT}/serving_native/candidates/moe_w13_direct_launch.py"
EXPECTED_SHA="3e857a1c88023e3a459d4848d20008f93a7766e86934b349420b836070abedb0"

if [[ "${CUDA_VISIBLE_DEVICES:-}" != "0,1,2,3" ]]; then
  echo "EP4 profiling requires wrapper-provided CUDA_VISIBLE_DEVICES=0,1,2,3" >&2
  exit 64
fi
if ! command -v nsys >/dev/null 2>&1; then
  echo "EP4 profiling requires Nsight Systems" >&2
  exit 64
fi
if [[ ! -d "${OUTPUT}/results" || ! -f "${OUTPUT}/campaign_summary.json" ]]; then
  echo "completed EP4 timing campaign is missing: ${OUTPUT}" >&2
  exit 64
fi
if ! "${PY}" - "${OUTPUT}/campaign_summary.json" <<'PY'
import json
import sys

payload = json.load(open(sys.argv[1]))
raise SystemExit(0 if payload.get("passed") is True and not payload.get("errors") else 1)
PY
then
  echo "EP4 timing campaign did not pass strict reduction: ${OUTPUT}" >&2
  exit 2
fi
if [[ "$(find "${OUTPUT}/results" -name '*.json' -type f | wc -l)" -ne 30 ]]; then
  echo "EP4 profiling requires all 30 paired timing records" >&2
  exit 2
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

mkdir -p \
  "${OUTPUT}/profiles"/{analysis,commands,harness,logs,reports}
if find "${OUTPUT}/profiles/reports" -name '*.nsys-rep' -type f | grep -q .; then
  echo "refusing to overwrite an existing EP4 Nsys report" >&2
  exit 64
fi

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
export SGLANG_GLM52_OPT_HIT_FILE="${OUTPUT}/profiles/glm52_opt_hits.json"
export SGLANG_DEEPEP_BF16_DISPATCH=0
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=128

{
  echo "captured_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "scope=eager_ep4_structural_profile_not_production"
  echo "kernel_harness_head=$(git -C "${ROOT}" rev-parse HEAD)"
  echo "sglang_head=$(git -C "${SGLANG}" rev-parse HEAD)"
  echo "candidate=${DIRECT}"
  sha256sum "${DIRECT}"
  echo "stock_deepep_overlay=${OVERLAY}"
  echo "stock_deepep_extension=${extensions[0]}"
  echo "stock_deepep_extension_sha256=${actual_sha}"
  nsys --version
} >"${OUTPUT}/profiles/provenance.log" 2>&1

profile_temp="$(mktemp -d)"
trap 'rm -rf -- "${profile_temp}"' EXIT
for bucket in m16 m32; do
  task="ep4_deepep_ll_moe_region_decode_${bucket}"
  base="direct_${bucket}"
  report="${OUTPUT}/profiles/reports/${base}"
  command="${OUTPUT}/profiles/commands/${base}.txt"
  printf '%q ' \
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
    --output "${OUTPUT}/profiles/harness/${base}.json" >"${command}"
  printf '\n' >>"${command}"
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
    --report=cuda_api_trace --format=csv \
    "${report}.nsys-rep" \
    >"${OUTPUT}/profiles/analysis/${base}_cuda_api_trace.csv"
  nsys stats --sqlite="${sqlite}" \
    --report=cuda_kern_exec_trace:mangled --format=csv \
    "${report}.nsys-rep" \
    >"${OUTPUT}/profiles/analysis/${base}_cuda_kern_exec_trace.csv"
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

"${PY}" "${ROOT}/serving_native/tools/summarize_moe_w13_ep4_profiles.py" \
  "${OUTPUT}" >"${OUTPUT}/profiles/summarizer.log" 2>&1

find "${OUTPUT}" -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum \
  >"${OUTPUT}/SHA256SUMS"
echo "EP4 profiles complete: ${OUTPUT}"
