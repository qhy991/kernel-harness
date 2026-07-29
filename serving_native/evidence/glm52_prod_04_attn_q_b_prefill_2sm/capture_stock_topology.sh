#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/qinhaiyan/glm52-v2-goal-runs/worktrees/04-attn-q-b-prefill/kernel-harness
SGLANG_ROOT=/home/qinhaiyan/glm52-v2-goal-runs/worktrees/04-attn-q-b-prefill/sglang
CACHE_ROOT=/home/qinhaiyan/glm52-v2-goal-runs/cache/04-attn_q_b_prefill/sglang_deep_gemm/cache
OUT="${1:?usage: capture_stock_topology.sh OUTPUT_DIR}"

: "${CUDA_VISIBLE_DEVICES:?run only through with_flexible_gpu.sh}"

KEY=kernel.sm100_fp8_fp4_gemm_1d1d.5555bbc002eeba36abda9214e8606d6c
KERNEL_DIR="${CACHE_ROOT}/${KEY}"
IMPL="${SGLANG_ROOT}/third_party/DeepGEMM-GLM52/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh"
LAUNCH="${SGLANG_ROOT}/third_party/DeepGEMM-GLM52/csrc/jit_kernels/impls/sm100_fp8_fp4_gemm_1d1d.hpp"
HANDLE="${SGLANG_ROOT}/third_party/DeepGEMM-GLM52/csrc/jit/handle.hpp"

mkdir -p "${OUT}"
test -s "${KERNEL_DIR}/kernel.cu"
test -s "${KERNEL_DIR}/kernel.cubin"

cp "${KERNEL_DIR}/kernel.cu" "${OUT}/stock_kernel.cu"
cp "${KERNEL_DIR}/kernel.cubin" "${OUT}/stock_kernel.cubin"

cuobjdump --dump-resource-usage "${KERNEL_DIR}/kernel.cubin" \
  >"${OUT}/stock_resource.txt" 2>&1
cuobjdump --dump-sass "${KERNEL_DIR}/kernel.cubin" \
  >"${OUT}/stock_sass.txt" 2>&1
cuobjdump --dump-ptx "${KERNEL_DIR}/kernel.cubin" \
  >"${OUT}/stock_embedded_ptx.txt" 2>&1
nvdisasm "${KERNEL_DIR}/kernel.cubin" \
  >"${OUT}/stock_nvdisasm.txt" 2>&1

{
  rg -n "UTCQMMA\\.(1CTA|2CTA)|UTMALDG|UTMASTG|UTCCP|TMEM" \
    "${OUT}/stock_sass.txt" || true
} >"${OUT}/stock_topology_instructions.txt"

{
  printf 'selected_cache_key=%s\n' "${KEY}"
  printf 'expected_compiled_dims=\n'
  printf 'expected_block_m=128\n'
  printf 'expected_block_n=224\n'
  printf 'expected_block_k=128\n'
  printf 'expected_num_stages=6\n'
  printf 'expected_num_sms_per_cluster=2\n'
  printf 'expected_swap_ab=false\n'
  printf 'expected_num_sms=148\n'
  sha256sum "${KERNEL_DIR}/kernel.cu" "${KERNEL_DIR}/kernel.cubin"
} >"${OUT}/selected_stock_jit_manifest.txt"

{
  nl -ba "${IMPL}" | sed -n '19,145p'
  nl -ba "${IMPL}" | sed -n '345,430p'
  nl -ba "${IMPL}" | sed -n '625,645p'
} >"${OUT}/deep_gemm_impl_topology_source.txt"

{
  nl -ba "${LAUNCH}" | sed -n '40,110p'
  nl -ba "${LAUNCH}" | sed -n '140,175p'
} >"${OUT}/deep_gemm_launch_source.txt"

{
  nl -ba "${HANDLE}" | sed -n '70,115p'
  nl -ba "${HANDLE}" | sed -n '170,220p'
} >"${OUT}/deep_gemm_cluster_launch_source.txt"

{
  printf 'Selected stock symbol and captured launch from A0 profiler/graph:\n'
  rg -n "sm100_fp8_fp4_gemm_1d1d_impl|\"cluster\"|\"grid\"|\"block\"" \
    "${OUT}/../linear_attn_q_b_prefill_m4096_eager_identity.json" \
    "${OUT}/../stock_reachability_cluster_run1.json"
} >"${OUT}/selected_runtime_symbol_and_launch.txt"

find "${OUT}" -maxdepth 1 -type f ! -name SHA256SUMS -print0 \
  | sort -z \
  | xargs -0 sha256sum >"${OUT}/SHA256SUMS"
