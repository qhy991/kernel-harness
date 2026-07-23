#!/usr/bin/env bash
# Invoke this entire script as the direct child of with_all_gpus_lock.sh.
set -euo pipefail

HARNESS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
SGLANG_ROOT="/home/qinhaiyan/glm52-goal-runs/19-moe_w13_decode_kernel/sglang"
DEEPEP_OVERLAY="/home/qinhaiyan/glm52-goal-runs/06-moe_w2_decode_pack_launch/sglang/build/deepep-overlay"
EVIDENCE_DIR="${HARNESS_ROOT}/serving_native/evidence/19_moe_w13_decode_kernel"
OUTPUT_DIR="${1:-${EVIDENCE_DIR}/raw/ep4}"
CANDIDATE="${HARNESS_ROOT}/serving_native/candidates/moe_w13_deepgemm_overlay_ep4_region.py"
PYTHON_BIN="${HARNESS_ROOT}/.venv/bin/python"
EXPECTED_DEEPEP_SHA="3e857a1c88023e3a459d4848d20008f93a7766e86934b349420b836070abedb0"

if [[ "${CUDA_VISIBLE_DEVICES:-}" != "0,1,2,3" ]]; then
  echo "EP4 diagnostic requires wrapper-provided CUDA_VISIBLE_DEVICES=0,1,2,3" >&2
  exit 64
fi
if [[ -e "${OUTPUT_DIR}" ]]; then
  echo "refusing to overwrite EP4 evidence: ${OUTPUT_DIR}" >&2
  exit 64
fi
shopt -s nullglob
extensions=("${DEEPEP_OVERLAY}"/deep_ep_cpp*.so)
shopt -u nullglob
if [[ ${#extensions[@]} -ne 1 ]]; then
  echo "expected exactly one DeepEP extension in ${DEEPEP_OVERLAY}" >&2
  exit 64
fi
actual_sha="$(sha256sum "${extensions[0]}" | awk '{print $1}')"
if [[ "${actual_sha}" != "${EXPECTED_DEEPEP_SHA}" ]]; then
  echo "DeepEP extension hash mismatch: ${actual_sha}" >&2
  exit 64
fi

mkdir -p "${OUTPUT_DIR}/results" "${OUTPUT_DIR}/logs"
export SGLANG_ROOT
export KERNEL_HARNESS_PYTHON="${PYTHON_BIN}"
export PYTHONNOUSERSITE=1
export PYTHONPATH="${DEEPEP_OVERLAY}:${SGLANG_ROOT}/python:${HARNESS_ROOT}"
export SGLANG_GLM52_OPT=0
export SGLANG_DEEPGEMM_PDL=1
export SGLANG_ENABLE_JIT_DEEPGEMM=1
export SGLANG_JIT_DEEPGEMM_PRECOMPILE=0
export SGLANG_JIT_DEEPGEMM_FAST_WARMUP=0
export SGLANG_OPT_USE_JIT_EP_ACTIVATION=1
export SGLANG_MASKED_GEMM_FAST_ACT=0
export SGLANG_DEEPEP_BF16_DISPATCH=0
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=128
export SGLANG_DG_CACHE_DIR="${EVIDENCE_DIR}/ep4_stock_jit_cache"
export DG_JIT_CACHE_DIR="${SGLANG_DG_CACHE_DIR}"
export SGLANG_GLM52_DEEPGEMM_VARIANT="w13-bm32-a674bcf69"
export SGLANG_GLM52_DEEPGEMM_MANIFEST="${SGLANG_ROOT}/third_party/deepgemm_glm52/manifest.json"
export DG_PRINT_CONFIGS=1

{
  echo "captured_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "scope=EP4_DIAGNOSTIC_NOT_EP8"
  echo "kernel_harness_head=$(git -C "${HARNESS_ROOT}" rev-parse HEAD)"
  echo "sglang_head=$(git -C "${SGLANG_ROOT}" rev-parse HEAD)"
  echo "deepep_overlay=${DEEPEP_OVERLAY}"
  echo "deepep_extension=${extensions[0]}"
  echo "deepep_extension_sha256=${actual_sha}"
  git -C "${HARNESS_ROOT}" status --short --untracked-files=all
  git -C "${SGLANG_ROOT}" status --short --untracked-files=all
  nvidia-smi topo -m
  nvidia-smi \
    --query-gpu=index,uuid,name,pci.bus_id,driver_version,pstate,clocks.current.sm,clocks.current.memory \
    --format=csv
  "${PYTHON_BIN}" - <<'PY'
from pathlib import Path
import deep_ep

print(f"deep_ep_import={Path(deep_ep.__file__).resolve()}")
PY
} >"${OUTPUT_DIR}/provenance.log" 2>&1

for trial in 1 2 3; do
  for task in \
    ep4_deepep_ll_dispatch_decode_m16 \
    ep4_deepep_ll_dispatch_decode_m32 \
    ep4_deepep_ll_combine_decode_m16 \
    ep4_deepep_ll_combine_decode_m32; do
    "${HARNESS_ROOT}/serving_native/run.sh" "${task}" \
      --warmup 3 --repeat 20 \
      --output "${OUTPUT_DIR}/results/${task}_stock_trial${trial}.json" \
      >"${OUTPUT_DIR}/logs/${task}_stock_trial${trial}.log" 2>&1
  done

  for task in \
    ep4_deepep_ll_moe_region_decode_m16 \
    ep4_deepep_ll_moe_region_decode_m32; do
    "${HARNESS_ROOT}/serving_native/run.sh" "${task}" \
      --candidate "${CANDIDATE}" \
      --warmup 5 --repeat 50 \
      --output "${OUTPUT_DIR}/results/${task}_overlay_trial${trial}.json" \
      >"${OUTPUT_DIR}/logs/${task}_overlay_trial${trial}.log" 2>&1
  done
done

find "${OUTPUT_DIR}" -type f ! -name SHA256SUMS -print0 | sort -z |
  xargs -0 sha256sum >"${OUTPUT_DIR}/SHA256SUMS"
