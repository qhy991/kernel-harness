#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/qinhaiyan/glm52-v2-goal-runs/worktrees/03-attn-q-b-decode-1sm/kernel-harness
SGLANG_ROOT=/home/qinhaiyan/glm52-v2-goal-runs/worktrees/03-attn-q-b-decode-1sm/sglang
CACHE_ROOT=/home/qinhaiyan/glm52-v2-goal-runs/cache/03-attn_q_b_decode_1sm/sglang_deep_gemm/cache
OUT="${1:?usage: capture_stock_topology.sh OUTPUT_DIR}"

: "${CUDA_VISIBLE_DEVICES:?run only through with_flexible_gpu.sh}"

M16_DIR="${CACHE_ROOT}/kernel.sm100_fp8_fp4_gemm_1d1d.c7ec055b16cab8705130b74314604a68"
M32_DIR="${CACHE_ROOT}/kernel.sm100_fp8_fp4_gemm_1d1d.48f794af82da2badbb8cbb7a62a5c198"
IMPL="${SGLANG_ROOT}/third_party/DeepGEMM-GLM52/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh"
LAUNCH="${SGLANG_ROOT}/third_party/DeepGEMM-GLM52/csrc/jit_kernels/impls/sm100_fp8_fp4_gemm_1d1d.hpp"
HANDLE="${SGLANG_ROOT}/third_party/DeepGEMM-GLM52/csrc/jit/handle.hpp"

mkdir -p "${OUT}"

for spec in "m16:${M16_DIR}" "m32:${M32_DIR}"; do
  label="${spec%%:*}"
  directory="${spec#*:}"
  test -s "${directory}/kernel.cu"
  test -s "${directory}/kernel.cubin"
  cp "${directory}/kernel.cu" "${OUT}/${label}_kernel.cu"
  cp "${directory}/kernel.cubin" "${OUT}/${label}_kernel.cubin"
  cuobjdump --dump-resource-usage "${directory}/kernel.cubin" \
    >"${OUT}/${label}_resource.txt" 2>&1
  cuobjdump --dump-sass "${directory}/kernel.cubin" \
    >"${OUT}/${label}_sass.txt" 2>&1
  cuobjdump --dump-ptx "${directory}/kernel.cubin" \
    >"${OUT}/${label}_embedded_ptx.txt" 2>&1
  nvdisasm "${directory}/kernel.cubin" \
    >"${OUT}/${label}_nvdisasm.txt" 2>&1
  {
    rg -n "UTCQMMA\\.(1CTA|2CTA)|UTMALDG|UTMASTG|UTCCP|TMEM" \
      "${OUT}/${label}_sass.txt" || true
  } >"${OUT}/${label}_topology_instructions.txt"
done

{
  nl -ba "${IMPL}" | sed -n '19,125p'
  nl -ba "${IMPL}" | sed -n '345,425p'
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
  printf 'M16 selected symbol from A0 profiler:\n'
  rg -n "sm100_fp8_fp4_gemm_1d1d_impl" \
    "${OUT}/../linear_attn_q_b_decode_m16_eager_identity.json"
  printf '\nM32 selected symbol from A0 profiler:\n'
  rg -n "sm100_fp8_fp4_gemm_1d1d_impl" \
    "${OUT}/../linear_attn_q_b_decode_m32_eager_identity.json"
} >"${OUT}/selected_runtime_symbols.txt"

find "${OUT}" -maxdepth 1 -type f ! -name SHA256SUMS -print0 \
  | sort -z \
  | xargs -0 sha256sum >"${OUT}/SHA256SUMS"
