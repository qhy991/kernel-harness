#!/usr/bin/env bash
set -euo pipefail

HARNESS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
EVIDENCE_DIR="${HARNESS_ROOT}/serving_native/evidence/19_moe_w13_decode_kernel"
SGLANG_TREE="/home/qinhaiyan/glm52-goal-runs/19-moe_w13_decode_kernel/sglang"
PROFILE="${EVIDENCE_DIR}/profile_w13_once.py"
CANDIDATE="${HARNESS_ROOT}/serving_native/candidates/moe_w13_deepgemm_overlay.py"
PYTHON_BIN="${HARNESS_ROOT}/.venv/bin/python"

export CUDA_VISIBLE_DEVICES=0
export SGLANG_ROOT="${SGLANG_TREE}"
export PYTHONPATH="${SGLANG_TREE}/python:${HARNESS_ROOT}"
export SGLANG_JIT_DEEPGEMM_PRECOMPILE=0
export SGLANG_DG_CACHE_DIR="${EVIDENCE_DIR}/fp8_profile_stock_jit_cache"
export DG_JIT_CACHE_DIR="${SGLANG_DG_CACHE_DIR}"
export SGLANG_GLM52_DEEPGEMM_VARIANT="w13-bm32-a674bcf69"
export SGLANG_GLM52_DEEPGEMM_MANIFEST="${SGLANG_TREE}/third_party/deepgemm_glm52/manifest.json"
export DG_JIT_DEBUG=0
export DG_PRINT_CONFIGS=1
export DG_JIT_PTXAS_VERBOSE=0
export DG_JIT_WITH_LINEINFO=1

mkdir -p "${EVIDENCE_DIR}/raw" "${SGLANG_DG_CACHE_DIR}"
nvidia-smi --query-gpu=index,uuid,name,pci.bus_id,clocks.sm,clocks.mem,power.limit \
  --format=csv,noheader > "${EVIDENCE_DIR}/raw/fp8_profile_gpu_inventory.csv"

for mode in stock overlay; do
  candidate_args=()
  if [[ "${mode}" == "overlay" ]]; then
    candidate_args=(--candidate "${CANDIDATE}")
  fi
  for bucket in m16 m32; do
    task="moe_w13_grouped_decode_${bucket}"
    stem="clean_fp8_nsys_${mode}_${bucket}"
    nsys profile \
      --trace=cuda,nvtx,osrt \
      --capture-range=nvtx \
      --nvtx-capture=glm52_w13_profile \
      --capture-range-end=stop \
      --sample=none \
      --cpuctxsw=none \
      --force-overwrite=true \
      --output="${EVIDENCE_DIR}/raw/${stem}" \
      "${PYTHON_BIN}" "${PROFILE}" "${task}" \
      "${candidate_args[@]}" \
      --output "${EVIDENCE_DIR}/raw/${stem}_launch.json" \
      > "${EVIDENCE_DIR}/raw/${stem}.log" 2>&1
    nsys stats \
      --report cuda_gpu_kern_sum,cuda_api_sum \
      --format csv \
      "${EVIDENCE_DIR}/raw/${stem}.nsys-rep" \
      > "${EVIDENCE_DIR}/raw/${stem}_stats.csv"

    stem="clean_fp8_ncu_${mode}_${bucket}"
    ncu \
      --config-file off \
      --target-processes all \
      --replay-mode kernel \
      --set full \
      --kernel-name 'regex:sm100_fp8_fp4_gemm_1d1d_impl' \
      --launch-skip 1 \
      --launch-count 1 \
      --force-overwrite \
      --export "${EVIDENCE_DIR}/raw/${stem}" \
      "${PYTHON_BIN}" "${PROFILE}" "${task}" \
      "${candidate_args[@]}" \
      --output "${EVIDENCE_DIR}/raw/${stem}_launch.json" \
      > "${EVIDENCE_DIR}/raw/${stem}.log" 2>&1
    ncu --import "${EVIDENCE_DIR}/raw/${stem}.ncu-rep" --page raw --csv \
      > "${EVIDENCE_DIR}/raw/${stem}.csv"
  done
done
