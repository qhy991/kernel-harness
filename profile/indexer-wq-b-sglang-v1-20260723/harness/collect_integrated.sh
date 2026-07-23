#!/usr/bin/env bash
set -euo pipefail

KERNEL_HARNESS_ROOT=/home/qinhaiyan/glm52-goal-runs/15-indexer_wq_b_decode/kernel-harness
SGLANG_WORKTREE_ROOT=/home/qinhaiyan/glm52-goal-runs/15-indexer_wq_b_decode/sglang
PROFILE_RUN_DIR="${PROFILE_RUN_DIR:-${KERNEL_HARNESS_ROOT}/profile/indexer-wq-b-sglang-v1-20260723}"
REPORTS_DIR="${PROFILE_RUN_DIR}/reports"
ANALYSIS_DIR="${PROFILE_RUN_DIR}/analysis"
TRITON_RUN_CACHE="${REPORTS_DIR}/triton_cache"
CANDIDATE="${KERNEL_HARNESS_ROOT}/serving_native/candidates/indexer_wq_b_sglang_dispatch.py"
PROFILE_ONCE="${KERNEL_HARNESS_ROOT}/profile/indexer-wq-b-packed-v2-20260723/harness/profile_candidate_once.py"
RUNNER="${KERNEL_HARNESS_ROOT}/serving_native/run.sh"
PYTHON="${KERNEL_HARNESS_ROOT}/.venv/bin/python"
NSYS=/usr/local/cuda/bin/nsys
NCU=/usr/local/cuda/bin/ncu
SGLANG_KERNEL="${SGLANG_WORKTREE_ROOT}/python/sglang/srt/layers/glm52_opt/kernels/indexer_wq_b_packed.py"
SGLANG_DISPATCH="${SGLANG_WORKTREE_ROOT}/python/sglang/srt/layers/glm52_opt/fp8_gemm.py"
SGLANG_REGISTRY="${SGLANG_WORKTREE_ROOT}/python/sglang/srt/layers/glm52_opt/registry.py"

mkdir -p "${REPORTS_DIR}" "${ANALYSIS_DIR}" "${TRITON_RUN_CACHE}"
exec > >(tee -a "${ANALYSIS_DIR}/collection.log") 2>&1

export SGLANG_ROOT="${SGLANG_WORKTREE_ROOT}"
export SGLANG_GLM52_OPT=0
unset SGLANG_GLM52_OPT_PROFILE
unset SGLANG_GLM52_OPT_OPS
unset SGLANG_GLM52_OPT_M_BUCKETS
unset SGLANG_GLM52_ALLOW_ABI_ADAPTER
unset DG_JIT_CACHE_DIR
unset DG_JIT_DEBUG
unset DG_JIT_WITH_LINEINFO
unset DG_JIT_PTXAS_VERBOSE
unset DG_JIT_PTXAS_CHECK
unset DG_JIT_DUMP_PTX
unset DG_JIT_DUMP_SASS
unset DG_JIT_PRINT_COMPILER_COMMAND
unset DG_JIT_PRINT_LOAD_TIME
export SGLANG_GLM52_OPT_HIT_FILE="${ANALYSIS_DIR}/dispatch_hits.json"
export TRITON_CACHE_DIR="${TRITON_RUN_CACHE}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${SGLANG_WORKTREE_ROOT}/python:${KERNEL_HARNESS_ROOT}:${PYTHONPATH:-}"

date --iso-8601=seconds
nvidia-smi \
  --query-gpu=index,uuid,name,pci.bus_id,clocks.current.sm,clocks.max.sm,power.limit \
  --format=csv,noheader
"${PYTHON}" "${KERNEL_HARNESS_ROOT}/testbench/bin/check_env.py" \
  | tee "${ANALYSIS_DIR}/check_env.txt"
git -C "${KERNEL_HARNESS_ROOT}" rev-parse HEAD
git -C "${KERNEL_HARNESS_ROOT}" status --short
git -C "${SGLANG_WORKTREE_ROOT}" rev-parse HEAD
git -C "${SGLANG_WORKTREE_ROOT}" status --short
sha256sum \
  "${CANDIDATE}" \
  "${PROFILE_ONCE}" \
  "${SGLANG_KERNEL}" \
  "${SGLANG_DISPATCH}" \
  "${SGLANG_REGISTRY}" \
  | tee "${ANALYSIS_DIR}/source_sha256.txt"

"${PYTHON}" "${PROFILE_ONCE}" linear_indexer_wq_b_decode_m16 "${CANDIDATE}" \
  | tee "${ANALYSIS_DIR}/candidate_preflight_m16.log"
"${PYTHON}" "${PROFILE_ONCE}" linear_indexer_wq_b_decode_m32 "${CANDIDATE}" \
  | tee "${ANALYSIS_DIR}/candidate_preflight_m32.log"

run_paired() {
  local task_name=$1
  local tag=$2
  "${RUNNER}" "${task_name}" \
    --candidate "${CANDIDATE}" \
    --warmup 10 \
    --repeat 50 \
    --output "${REPORTS_DIR}/${tag}.json" \
    | tee "${ANALYSIS_DIR}/${tag}.stdout.log"
}

profile_nsys() {
  local task_name=$1
  local tag=$2
  local report_base="${REPORTS_DIR}/nsys_${tag}"
  "${NSYS}" profile \
    --force-overwrite=true \
    --trace=cuda,nvtx,osrt \
    --sample=none \
    --cpuctxsw=none \
    --capture-range=cudaProfilerApi \
    --capture-range-end=stop \
    --output="${report_base}" \
    "${PYTHON}" "${PROFILE_ONCE}" "${task_name}" "${CANDIDATE}" \
      --cuda-profiler-range
  "${NSYS}" stats \
    --force-export=true \
    --report cuda_gpu_kern_sum,cuda_gpu_trace,cuda_kern_exec_trace \
    "${report_base}.nsys-rep" \
    | tee "${ANALYSIS_DIR}/nsys_${tag}_stats.txt"
}

profile_ncu_m16() {
  local full_base="${REPORTS_DIR}/ncu_full_integrated_m16"
  local source_base="${REPORTS_DIR}/ncu_source_integrated_m16"

  "${NCU}" \
    --target-processes all \
    --profile-from-start off \
    --set full \
    --section PmSampling \
    --section PmSampling_WarpStates \
    --kernel-name "regex:.*indexer_wq_b_packed_kernel.*" \
    --kernel-name-base demangled \
    --launch-count 1 \
    --force-overwrite \
    --export "${full_base}" \
    "${PYTHON}" "${PROFILE_ONCE}" linear_indexer_wq_b_decode_m16 "${CANDIDATE}" \
      --cuda-profiler-range

  "${NCU}" \
    --target-processes all \
    --profile-from-start off \
    --set source \
    --section SourceCounters \
    --kernel-name "regex:.*indexer_wq_b_packed_kernel.*" \
    --kernel-name-base demangled \
    --launch-count 1 \
    --force-overwrite \
    --import-source yes \
    --source-folders "${SGLANG_WORKTREE_ROOT},${TRITON_RUN_CACHE}" \
    --export "${source_base}" \
    "${PYTHON}" "${PROFILE_ONCE}" linear_indexer_wq_b_decode_m16 "${CANDIDATE}" \
      --cuda-profiler-range

  "${NCU}" --import "${full_base}.ncu-rep" --page details --print-details all \
    | tee "${ANALYSIS_DIR}/ncu_full_integrated_m16_details.txt"
  "${NCU}" --import "${full_base}.ncu-rep" --page raw --csv \
    | tee "${ANALYSIS_DIR}/ncu_full_integrated_m16_raw.csv"
  "${NCU}" --import "${source_base}.ncu-rep" --page source \
    | tee "${ANALYSIS_DIR}/ncu_source_integrated_m16.txt"
}

run_paired linear_indexer_wq_b_decode_m16 integrated_m16_run1
run_paired linear_indexer_wq_b_decode_m32 integrated_m32_run1
run_paired linear_indexer_wq_b_decode_m16 integrated_m16_run2
run_paired linear_indexer_wq_b_decode_m32 integrated_m32_run2
run_paired linear_indexer_wq_b_decode_m16 integrated_m16_run3
run_paired linear_indexer_wq_b_decode_m32 integrated_m32_run3

profile_nsys linear_indexer_wq_b_decode_m16 integrated_m16
profile_nsys linear_indexer_wq_b_decode_m32 integrated_m32
profile_ncu_m16

find "${TRITON_RUN_CACHE}" -type f -print \
  | sort \
  | tee "${ANALYSIS_DIR}/triton_cache_files.txt"
find "${TRITON_RUN_CACHE}" -type f -print0 \
  | sort -z \
  | xargs -0 -r sha256sum \
  | tee "${ANALYSIS_DIR}/triton_cache_sha256.txt"
date --iso-8601=seconds
