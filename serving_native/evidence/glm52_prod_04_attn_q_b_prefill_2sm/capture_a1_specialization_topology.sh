#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/qinhaiyan/glm52-v2-goal-runs/worktrees/04-attn-q-b-prefill/kernel-harness
CACHE_ROOT=/home/qinhaiyan/glm52-v2-goal-runs/cache/04-attn_q_b_prefill/sglang_deep_gemm/cache
OUT="${1:?usage: capture_a1_specialization_topology.sh OUTPUT_DIR}"

: "${CUDA_VISIBLE_DEVICES:?run only through with_flexible_gpu.sh}"
mkdir -p "${OUT}"

capture_one() {
  local variant="$1"
  local key="$2"
  local source_dir="${CACHE_ROOT}/kernel.sm100_fp8_fp4_gemm_1d1d.${key}"
  local target="${OUT}/${variant}"

  test -s "${source_dir}/kernel.cu"
  test -s "${source_dir}/kernel.cubin"
  mkdir -p "${target}"
  cp "${source_dir}/kernel.cu" "${target}/kernel.cu"
  cp "${source_dir}/kernel.cubin" "${target}/kernel.cubin"
  cuobjdump --dump-resource-usage "${source_dir}/kernel.cubin" \
    >"${target}/resource_usage.txt" 2>&1
  cuobjdump --dump-sass "${source_dir}/kernel.cubin" \
    >"${target}/sass.txt" 2>&1
  cuobjdump --dump-ptx "${source_dir}/kernel.cubin" \
    >"${target}/ptx.txt" 2>&1
  nvdisasm "${source_dir}/kernel.cubin" \
    >"${target}/nvdisasm.txt" 2>&1
  {
    printf 'variant=%s\n' "${variant}"
    printf 'cache_key=kernel.sm100_fp8_fp4_gemm_1d1d.%s\n' "${key}"
    sha256sum "${target}/kernel.cu" "${target}/kernel.cubin"
  } >"${target}/manifest.txt"
  find "${target}" -maxdepth 1 -type f ! -name SHA256SUMS -print0 \
    | sort -z \
    | xargs -0 sha256sum >"${target}/SHA256SUMS"
}

capture_one nk 4a14c3fa548456326baa45fa72605dd6
capture_one mnk 77af4173a5fcceee520a9b16e7d45c72

find "${OUT}" -type f ! -name SHA256SUMS -print0 \
  | sort -z \
  | xargs -0 sha256sum >"${OUT}/SHA256SUMS"
