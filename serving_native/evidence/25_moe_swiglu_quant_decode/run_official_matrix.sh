#!/usr/bin/env bash
set -euo pipefail

repo=/home/qinhaiyan/glm52-v2-goal-runs/worktrees/25-moe-swiglu-quant-decode/kernel-harness
cache=/home/qinhaiyan/glm52-v2-goal-runs/cache/25-moe_swiglu_quant_decode
result_dir="${cache}/official_results"
log_dir="${cache}/official_logs"
wrapper=/home/qinhaiyan/glm52-goal-runs/with_flexible_gpu.sh
install -d "${result_dir}" "${log_dir}"

run_one() {
  local label=$1
  local task=$2
  local mode=$3
  local candidate=${4:-}
  local output="${result_dir}/${label}.json"
  local log="${log_dir}/${label}.log"
  local audit="${log_dir}/${label}.audit.txt"
  local -a candidate_args=()
  if [[ -n "${candidate}" ]]; then
    candidate_args=(--candidate "${candidate}")
  fi

  printf 'START %s %s %s\n' "${label}" "${task}" "${mode}"
  (
    cd "${repo}"
    env \
      TRITON_CACHE_DIR="${cache}/triton" \
      TORCH_EXTENSIONS_DIR="${cache}/torch_extensions" \
      TVM_FFI_CACHE_DIR="${cache}/tvm_ffi" \
      DG_JIT_CACHE_DIR="${cache}/deepgemm" \
      SGLANG_DG_CACHE_DIR="${cache}/deepgemm" \
      SGLANG_CACHE_DIR="${cache}/sglang" \
      SGLANG_GLM52_OPT=0 \
      SGLANG_MASKED_GEMM_FAST_ACT=0 \
      SGLANG_OPT_USE_JIT_EP_ACTIVATION=1 \
      SGLANG_DEEPGEMM_PDL=1 \
      "${wrapper}" -- \
      serving_native/run.sh "${task}" \
        "${candidate_args[@]}" \
        --execution-mode "${mode}" \
        --warmup 3 \
        --repeat 10 \
        --series 3 \
        --output "${output}" >"${log}" 2>&1
    python3 serving_native/audit_result.py "${output}" >"${audit}" 2>&1
  )
  printf 'DONE  %s\n' "${label}"
}

# Best correct Triton must fail at least one mandatory containing-region lane
# before the evidence-gated CUDA fallback can be considered.
run_one \
  triton_row_region_m16_em4_eager \
  moe_swiglu_region_decode_m16_em4 \
  eager \
  serving_native/candidates/swiglu_triton_row2048_w8.py
run_one \
  triton_row_region_m16_em4_cuda_graph \
  moe_swiglu_region_decode_m16_em4 \
  cuda_graph \
  serving_native/candidates/swiglu_triton_row2048_w8.py

tasks=(
  moe_swiglu_quant_decode_m16_em4
  moe_swiglu_quant_decode_m16_em5
  moe_swiglu_quant_decode_m32_em8
  moe_swiglu_quant_decode_m32_em9
  moe_swiglu_region_decode_m16_em4
  moe_swiglu_region_decode_m16_em5
  moe_swiglu_region_decode_m32_em8
  moe_swiglu_region_decode_m32_em9
)

for task in "${tasks[@]}"; do
  for mode in eager cuda_graph; do
    run_one \
      "cuda_${task}_${mode}" \
      "${task}" \
      "${mode}" \
      serving_native/candidates/swiglu_cuda_valid_cta.py
    run_one \
      "identity_${task}_${mode}" \
      "${task}" \
      "${mode}"
  done
done

printf 'OFFICIAL MATRIX COMPLETE\n'
