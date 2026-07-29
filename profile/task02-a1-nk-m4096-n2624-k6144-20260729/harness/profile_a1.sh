#!/usr/bin/env bash
set -euo pipefail

if [[ "$#" -ne 1 || ( "$1" != "full" && "$1" != "source" ) ]]; then
  echo "usage: $0 {full|source}" >&2
  exit 64
fi

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
run_dir="$repo_root/profile/task02-a1-nk-m4096-n2624-k6144-20260729"
cache_root="/home/qinhaiyan/glm52-v2-goal-runs/cache/02-attn_fused_qkv_a_prefill"
kernel_regex='regex:.*sm100_fp8_fp4_gemm_1d1d_impl.*2624u.*6144u.*224u.*'

common_env=(
  "CUDA_CACHE_PATH=$cache_root/cuda"
  "TORCH_EXTENSIONS_DIR=$cache_root/torch_extensions"
  "TRITON_CACHE_DIR=$cache_root/triton"
  "DG_JIT_CACHE_DIR=$run_dir/harness/deepgemm_lineinfo"
  "DG_JIT_WITH_LINEINFO=1"
  "SGLANG_JIT_DEEPGEMM_PRECOMPILE=0"
)
runner=(
  "$repo_root/.venv/bin/python"
  "$repo_root/serving_native/runner.py"
  --task linear_fused_qkv_a_prefill_m4096
  --candidate "$repo_root/serving_native/candidates/fused_qkv_a_prefill_direct_nk.py"
  --warmup 3
  --repeat 50
  --series 3
  --execution-mode eager
  --output "$run_dir/analysis/${1}_runner_result.json"
)

mkdir -p "$run_dir/reports" "$run_dir/analysis" "$run_dir/harness/deepgemm_lineinfo"

if [[ "$1" == "full" ]]; then
  exec env "${common_env[@]}" ncu \
    --set full \
    --section PmSampling \
    --section PmSampling_WarpStates \
    --kernel-name-base demangled \
    -k "$kernel_regex" \
    -c 1 \
    -o "$run_dir/reports/full_a1_nk" \
    "${runner[@]}"
fi

exec env "${common_env[@]}" ncu \
  --set source \
  --section SourceCounters \
  --kernel-name-base demangled \
  -k "$kernel_regex" \
  -c 1 \
  -o "$run_dir/reports/source_a1_nk" \
  "${runner[@]}"
