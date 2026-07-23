#!/usr/bin/env bash
set -euo pipefail

KERNEL_HARNESS_ROOT=/home/qinhaiyan/glm52-goal-runs/15-indexer_wq_b_decode/kernel-harness
SGLANG_WORKTREE_ROOT=/home/qinhaiyan/glm52-goal-runs/15-indexer_wq_b_decode/sglang
PROFILE_RUN_DIR="${KERNEL_HARNESS_ROOT}/profile/indexer-wq-b-stock-v2-20260723"
REPORTS_DIR="${PROFILE_RUN_DIR}/reports"
ANALYSIS_DIR="${PROFILE_RUN_DIR}/analysis"
DG_PROFILE_CACHE="${REPORTS_DIR}/deepgemm_jit"
DG_GLOBAL_CACHE=/home/qinhaiyan/.cache/deep_gemm
DG_JIT_MARKER="${REPORTS_DIR}/deepgemm_jit_started.marker"
RUNNER="${KERNEL_HARNESS_ROOT}/serving_native/run.sh"
NSYS=/usr/local/cuda/bin/nsys
NCU=/usr/local/cuda/bin/ncu

mkdir -p "${REPORTS_DIR}" "${ANALYSIS_DIR}" "${DG_PROFILE_CACHE}"
touch "${DG_JIT_MARKER}"
exec > >(tee -a "${ANALYSIS_DIR}/collection.log") 2>&1

export SGLANG_ROOT="${SGLANG_WORKTREE_ROOT}"
export SGLANG_GLM52_OPT=0
unset SGLANG_GLM52_OPT_OPS
unset SGLANG_GLM52_OPT_M_BUCKETS
unset SGLANG_GLM52_OPT_ALLOW_ABI_ADAPTER
export PYTHONDONTWRITEBYTECODE=1

# Use a run-local cache where supported and snapshot any generated temporary
# files afterward. This installed DeepGEMM build always stages NVCC output in
# ~/.cache/deep_gemm/tmp even when DG_JIT_CACHE_DIR points elsewhere.
export DG_JIT_CACHE_DIR="${DG_PROFILE_CACHE}"
export DG_JIT_WITH_LINEINFO=1
export DG_JIT_DEBUG=1
export DG_JIT_PTXAS_VERBOSE=1
unset DG_JIT_PTXAS_CHECK
export DG_JIT_DUMP_PTX=1
export DG_JIT_DUMP_SASS=1
export DG_JIT_PRINT_COMPILER_COMMAND=1

date --iso-8601=seconds
uname -a
nvidia-smi -L
nvidia-smi \
  --query-gpu=index,uuid,name,pci.bus_id,clocks.current.sm,clocks.max.sm,power.limit \
  --format=csv,noheader
"${KERNEL_HARNESS_ROOT}/.venv/bin/python" \
  "${KERNEL_HARNESS_ROOT}/testbench/bin/check_env.py" \
  | tee "${ANALYSIS_DIR}/check_env.txt"
git -C "${KERNEL_HARNESS_ROOT}" rev-parse HEAD
git -C "${KERNEL_HARNESS_ROOT}" status --short
git -C "${SGLANG_WORKTREE_ROOT}" rev-parse HEAD
git -C "${SGLANG_WORKTREE_ROOT}" status --short
sha256sum \
  "${KERNEL_HARNESS_ROOT}/serving_native/runner.py" \
  "${KERNEL_HARNESS_ROOT}/serving_native/workloads.py" \
  "${SGLANG_WORKTREE_ROOT}/python/sglang/srt/layers/attention/dsa/dsa_indexer.py" \
  "${SGLANG_WORKTREE_ROOT}/python/sglang/srt/layers/quantization/fp8_utils.py" \
  | tee "${ANALYSIS_DIR}/source_sha256.txt"

run_stock_baseline() {
  local task_name=$1
  local tag=$2
  "${RUNNER}" "${task_name}" \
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
    --output="${report_base}" \
    "${RUNNER}" "${task_name}" \
      --warmup 3 \
      --repeat 5 \
      --output "${REPORTS_DIR}/nsys_${tag}.json"
  "${NSYS}" stats \
    --force-export=true \
    --report cuda_gpu_kern_sum,cuda_gpu_trace,cuda_kern_exec_trace \
    "${report_base}.nsys-rep" \
    | tee "${ANALYSIS_DIR}/nsys_${tag}_stats.txt"
}

profile_ncu() {
  local task_name=$1
  local tag=$2
  local full_base="${REPORTS_DIR}/ncu_full_${tag}"
  local source_base="${REPORTS_DIR}/ncu_source_${tag}"

  "${NCU}" \
    --target-processes all \
    --set full \
    --section PmSampling \
    --section PmSampling_WarpStates \
    --kernel-name "regex:.*gemm.*" \
    --kernel-name-base demangled \
    --launch-count 1 \
    --force-overwrite \
    --export "${full_base}" \
    "${RUNNER}" "${task_name}" --warmup 0 --repeat 1

  "${NCU}" \
    --target-processes all \
    --set source \
    --section SourceCounters \
    --kernel-name "regex:.*gemm.*" \
    --kernel-name-base demangled \
    --launch-count 1 \
    --force-overwrite \
    --import-source yes \
    --source-folders "${DG_PROFILE_CACHE},${DG_GLOBAL_CACHE}" \
    --export "${source_base}" \
    "${RUNNER}" "${task_name}" --warmup 0 --repeat 1

  "${NCU}" --import "${full_base}.ncu-rep" --page details --print-details all \
    | tee "${ANALYSIS_DIR}/ncu_full_${tag}_details.txt"
  "${NCU}" --import "${full_base}.ncu-rep" --page raw --csv \
    | tee "${ANALYSIS_DIR}/ncu_full_${tag}_raw.csv"
  "${NCU}" --import "${source_base}.ncu-rep" --page source \
    | tee "${ANALYSIS_DIR}/ncu_source_${tag}.txt"
}

snapshot_deepgemm_jit() {
  local capture_dir="${REPORTS_DIR}/deepgemm_jit_capture"
  local jit_file
  local relative_path
  mkdir -p "${capture_dir}"
  while IFS= read -r jit_file; do
    relative_path=${jit_file#"${DG_GLOBAL_CACHE}/"}
    mkdir -p "${capture_dir}/$(dirname "${relative_path}")"
    cp -p "${jit_file}" "${capture_dir}/${relative_path}"
  done < <(find "${DG_GLOBAL_CACHE}" -type f -newer "${DG_JIT_MARKER}" -print)
  find "${DG_PROFILE_CACHE}" "${capture_dir}" -type f -print \
    | sort \
    | tee "${ANALYSIS_DIR}/deepgemm_jit_files.txt"
}

run_stock_baseline linear_indexer_wq_b_decode_m16 stock_m16_run1
run_stock_baseline linear_indexer_wq_b_decode_m32 stock_m32_run1
run_stock_baseline linear_indexer_wq_b_decode_m16 stock_m16_run2
run_stock_baseline linear_indexer_wq_b_decode_m32 stock_m32_run2
run_stock_baseline linear_indexer_wq_b_decode_m16 stock_m16_run3
run_stock_baseline linear_indexer_wq_b_decode_m32 stock_m32_run3

profile_nsys linear_indexer_wq_b_decode_m16 stock_m16
profile_nsys linear_indexer_wq_b_decode_m32 stock_m32

profile_ncu linear_indexer_wq_b_decode_m16 stock_m16
profile_ncu linear_indexer_wq_b_decode_m32 stock_m32

snapshot_deepgemm_jit
date --iso-8601=seconds
