#!/usr/bin/env bash
set -euo pipefail

CACHE_ROOT=/home/qinhaiyan/glm52-v2-goal-runs/cache/12-indexer_wq_b_prefill/deepgemm/cache
OUT="${1:?usage: capture_deepgemm_topology.sh OUTPUT_DIR}"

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

capture_one stock bbea4ae19590f661cf95a2c82a2fa0b7
capture_one nk 0a42ee047a71eb470caed17542d48e86
capture_one mnk a2f190a78af2af42415dbe39496d8966

find "${OUT}" -type f ! -name SHA256SUMS -print0 \
  | sort -z \
  | xargs -0 sha256sum >"${OUT}/SHA256SUMS"
