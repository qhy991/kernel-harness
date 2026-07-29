#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/qinhaiyan/glm52-v2-goal-runs/worktrees/10-indexer-wq-b-decode/kernel-harness
SGLANG_ROOT=/home/qinhaiyan/glm52-v2-goal-runs/worktrees/10-indexer-wq-b-decode/sglang
CACHE_ROOT=/home/qinhaiyan/glm52-v2-goal-runs/cache/10_indexer_wq_b_decode/deepgemm/sglang/cache
OUT="${1:?usage: capture_stock_topology.sh OUTPUT_DIR}"
SELECTED="${CACHE_ROOT}/kernel.sm100_fp8_fp4_gemm_1d1d.c7ec055b16cab8705130b74314604a68"
IMPL="${SGLANG_ROOT}/third_party/DeepGEMM-GLM52/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh"
LAUNCH="${SGLANG_ROOT}/third_party/DeepGEMM-GLM52/csrc/jit_kernels/impls/sm100_fp8_fp4_gemm_1d1d.hpp"
HANDLE="${SGLANG_ROOT}/third_party/DeepGEMM-GLM52/csrc/jit/handle.hpp"

: "${CUDA_VISIBLE_DEVICES:?run only through with_flexible_gpu.sh}"
mkdir -p "${OUT}"
test -s "${SELECTED}/kernel.cu"
test -s "${SELECTED}/kernel.cubin"

for result in \
  "${OUT}/../stock_reachability_run1.json" \
  "${OUT}/../stock_reachability_run2.json"; do
  rg -q \
    'ELj16ELj128ELj128ELj1ELj128ELj128ELj128ELj12ELj128ELj128ELj2ELb1ELj148ELb1ELb1' \
    "${result}"
done

cp "${SELECTED}/kernel.cu" "${OUT}/stock_kernel.cu"
cp "${SELECTED}/kernel.cubin" "${OUT}/stock_kernel.cubin"
cuobjdump --dump-resource-usage "${SELECTED}/kernel.cubin" \
  >"${OUT}/stock_resource.txt" 2>&1
cuobjdump --dump-sass "${SELECTED}/kernel.cubin" \
  >"${OUT}/stock_sass.txt" 2>&1
cuobjdump --dump-ptx "${SELECTED}/kernel.cubin" \
  >"${OUT}/stock_embedded_ptx.txt" 2>&1
nvdisasm "${SELECTED}/kernel.cubin" \
  >"${OUT}/stock_nvdisasm.txt" 2>&1

{
  rg -n "UTCQMMA\\.(1CTA|2CTA)|UTMALDG|UTMASTG|UTCCP|TMEM" \
    "${OUT}/stock_sass.txt" || true
} >"${OUT}/stock_topology_instructions.txt"

{
  nl -ba "${IMPL}" | sed -n '19,135p'
  nl -ba "${IMPL}" | sed -n '330,440p'
  nl -ba "${IMPL}" | sed -n '610,660p'
} >"${OUT}/deep_gemm_impl_topology_source.txt"
{
  nl -ba "${LAUNCH}" | sed -n '35,180p'
  nl -ba "${HANDLE}" | sed -n '65,225p'
} >"${OUT}/deep_gemm_launch_and_cluster_source.txt"

{
  printf 'selected_cache=%s\n' "${SELECTED}"
  sha256sum "${SELECTED}/kernel.cu" "${SELECTED}/kernel.cubin"
  printf 'selected graph symbols:\n'
  rg -n "sm100_fp8_fp4_gemm_1d1d_impl" \
    "${OUT}/../stock_reachability_run1.json"
} >"${OUT}/selected_stock_manifest.txt"

find "${OUT}" -maxdepth 1 -type f ! -name SHA256SUMS -print0 \
  | sort -z \
  | xargs -0 sha256sum >"${OUT}/SHA256SUMS"
