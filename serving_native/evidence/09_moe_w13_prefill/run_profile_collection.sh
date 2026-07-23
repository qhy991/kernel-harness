#!/usr/bin/env bash
set -euo pipefail

# Invoke this entire script once through with_all_gpus_lock.sh. The component
# is single-rank, but the outer reservation serializes it with all other GPU
# work and pins all paired observations to physical B200 0.
ROOT=/home/qinhaiyan/glm52-goal-runs/09-moe_w13_prefill/kernel-harness
SGLANG=/home/qinhaiyan/glm52-goal-runs/09-moe_w13_prefill/sglang
TASK=moe_w13_grouped_prefill_m4096
CANDIDATE=${ROOT}/serving_native/candidates/moe_w13_contig_psum.py
EVIDENCE=${ROOT}/serving_native/evidence/09_moe_w13_prefill
PAIR=${ROOT}/profile/moe-w13-prefill-paired-nsys-20260723a
STOCK=${ROOT}/profile/moe-w13-prefill-stock-ncu-20260723a
PSUM=${ROOT}/profile/moe-w13-prefill-psum-ncu-20260723a
CACHE=${PAIR}/harness/deep_gemm_lineinfo_cache

if [[ "${CUDA_VISIBLE_DEVICES:-}" != "0,1,2,3" ]]; then
  echo "invoke this script through with_all_gpus_lock.sh" >&2
  exit 64
fi
for path in "${PAIR}" "${STOCK}" "${PSUM}"; do
  if [[ -e "${path}" || -L "${path}" ]]; then
    echo "refusing to reuse profile directory: ${path}" >&2
    exit 64
  fi
done

KH_HEAD=$(git -C "${ROOT}" rev-parse HEAD)
KH_STATUS=$(git -C "${ROOT}" status --short --untracked-files=all)
SGLANG_HEAD=$(git -C "${SGLANG}" rev-parse HEAD)
SGLANG_STATUS=$(git -C "${SGLANG}" status --short --untracked-files=all)
mkdir -p \
  "${PAIR}"/{harness,reports,analysis} \
  "${STOCK}"/{harness,reports,analysis} \
  "${PSUM}"/{harness,reports,analysis}

cd "${ROOT}"
exec >"${EVIDENCE}/profile_collection_20260723a.log" 2>&1
export CUDA_VISIBLE_DEVICES=0
export SGLANG_ROOT="${SGLANG}"
export PYTHONPATH="${SGLANG}/python:${ROOT}"
export PYTHONNOUSERSITE=1
export SGLANG_GLM52_OPT=0
export SGLANG_DEEPGEMM_PDL=1
export SGLANG_ENABLE_JIT_DEEPGEMM=1
export SGLANG_JIT_DEEPGEMM_PRECOMPILE=0
export SGLANG_JIT_DEEPGEMM_FAST_WARMUP=0
export SGLANG_DG_CACHE_DIR="${CACHE}"
export DG_JIT_CACHE_DIR="${CACHE}"
export DG_JIT_WITH_LINEINFO=1
export DG_JIT_PRINT_COMPILER_COMMAND=1

echo "Kernel-Harness HEAD: ${KH_HEAD}"
printf 'Kernel-Harness pre-run status:\n%s\n' "${KH_STATUS:-<clean>}"
echo "SGLang HEAD: ${SGLANG_HEAD}"
printf 'SGLang pre-run status:\n%s\n' "${SGLANG_STATUS:-<clean>}"
sha256sum \
  serving_native/runner.py \
  serving_native/workloads.py \
  serving_native/fixtures/moe_w13_grouped_prefill_m4096_ep8_contract.json \
  serving_native/candidates/_moe_w13_contig_psum.py \
  serving_native/candidates/moe_w13_contig_psum.py \
  "${SGLANG}/python/sglang/srt/layers/deep_gemm_wrapper/entrypoint.py"
.venv/bin/python testbench/bin/check_env.py
nvidia-smi -i 0 \
  --query-gpu=index,uuid,name,clocks.current.sm,clocks.current.memory,pstate \
  --format=csv,noheader
ncu --version
nsys --version

# This original-binary harness is intentional: it retains the exact DeepGEMM
# JIT dispatcher, packed input ABI, and pre-existing L2/launch context. A fresh
# cache plus DG_JIT_WITH_LINEINFO=1 gives source/SASS attribution.
.venv/bin/python serving_native/runner.py \
  --task "${TASK}" --candidate "${CANDIDATE}" --warmup 3 --repeat 1 \
  --output "${PAIR}/harness/cache_prime.json"
find "${CACHE}" -type f -print0 | sort -z | xargs -0 sha256sum \
  >"${PAIR}/analysis/deep_gemm_lineinfo_cache.sha256"
find "${CACHE}" -type f -name '*.cubin' -print0 | sort -z \
  | while IFS= read -r -d '' cubin; do
      echo "FILE: ${cubin}"
      cuobjdump --dump-elf-symbols "${cubin}"
    done >"${PAIR}/analysis/deep_gemm_jit_symbols.txt"
rg -q 'ELNS_8GemmTypeE1E' "${PAIR}/analysis/deep_gemm_jit_symbols.txt"
rg -q 'ELNS_8GemmTypeE5E' "${PAIR}/analysis/deep_gemm_jit_symbols.txt"

nsys profile \
  --trace=cuda,nvtx,osrt \
  --sample=none \
  --cpuctxsw=none \
  --cuda-event-trace=true \
  --stats=false \
  --force-overwrite=false \
  --output="${PAIR}/reports/paired" \
  .venv/bin/python serving_native/runner.py \
  --task "${TASK}" --candidate "${CANDIDATE}" --warmup 3 --repeat 1 \
  --output "${PAIR}/harness/paired_runner.json"

nsys export --type=sqlite --force-overwrite=false \
  --output="${PAIR}/reports/paired.sqlite" \
  "${PAIR}/reports/paired.nsys-rep"
nsys stats --report=cuda_gpu_trace:mangled --format=csv \
  "${PAIR}/reports/paired.nsys-rep" \
  >"${PAIR}/analysis/cuda_gpu_trace.csv"
nsys stats --report=cuda_gpu_kern_gb_sum:mangled --format=csv \
  "${PAIR}/reports/paired.nsys-rep" \
  >"${PAIR}/analysis/cuda_gpu_kern_gb_sum.csv"
nsys stats --report=cuda_kern_exec_trace:mangled --format=csv \
  "${PAIR}/reports/paired.nsys-rep" \
  >"${PAIR}/analysis/cuda_kern_exec_trace.csv"

stock_count=$(awk '/ELNS_8GemmTypeE1E/{n++} END{print n+0}' \
  "${PAIR}/analysis/cuda_gpu_trace.csv")
psum_count=$(awk '/ELNS_8GemmTypeE5E/{n++} END{print n+0}' \
  "${PAIR}/analysis/cuda_gpu_trace.csv")
printf 'stock_E1=%s\npsum_E5=%s\n' "${stock_count}" "${psum_count}" \
  | tee "${PAIR}/analysis/matching_launch_counts.txt"
test "${stock_count}" -eq 5
test "${psum_count}" -eq 5

STOCK_RE='regex:^_ZN9deep_gemm28sm100_fp8_fp4_gemm_1d1d_implI.*ELNS_8GemmTypeE1E.*'
PSUM_RE='regex:^_ZN9deep_gemm28sm100_fp8_fp4_gemm_1d1d_implI.*ELNS_8GemmTypeE5E.*'
SOURCE_FOLDERS=${CACHE},${ROOT}/.venv/lib/python3.12/site-packages/deep_gemm/include
NCU_COMMON=(
  --config-file 0
  --target-processes all
  --devices 0
  --replay-mode kernel
  --clock-control boost
  --cache-control all
  --kernel-name-base mangled
  --rename-kernels 0
  --launch-skip 4
  --launch-count 1
  --import-source 1
  --source-folders "${SOURCE_FOLDERS}"
)

for arm in stock psum; do
  run_dir=${STOCK}
  kernel_re=${STOCK_RE}
  if [[ "${arm}" == "psum" ]]; then
    run_dir=${PSUM}
    kernel_re=${PSUM_RE}
  fi

  ncu "${NCU_COMMON[@]}" \
    --kernel-name "${kernel_re}" \
    --set basic \
    --log-file "${run_dir}/analysis/${arm}_smoke.log" \
    --export "${run_dir}/reports/${arm}_smoke" \
    .venv/bin/python serving_native/runner.py \
    --task "${TASK}" --candidate "${CANDIDATE}" --warmup 3 --repeat 1 \
    --output "${run_dir}/harness/${arm}_smoke_runner.json"

  ncu "${NCU_COMMON[@]}" \
    --kernel-name "${kernel_re}" \
    --set full \
    --section PmSampling \
    --section PmSampling_WarpStates \
    --log-file "${run_dir}/analysis/${arm}_full.log" \
    --export "${run_dir}/reports/${arm}_full" \
    .venv/bin/python serving_native/runner.py \
    --task "${TASK}" --candidate "${CANDIDATE}" --warmup 3 --repeat 1 \
    --output "${run_dir}/harness/${arm}_full_runner.json"

  # NCU 2026.1 on this host has no named `source` set. The explicit
  # SourceCounters section is the supported low-replay equivalent.
  ncu "${NCU_COMMON[@]}" \
    --kernel-name "${kernel_re}" \
    --set basic \
    --section SourceCounters \
    --log-file "${run_dir}/analysis/${arm}_source.log" \
    --export "${run_dir}/reports/${arm}_source" \
    .venv/bin/python serving_native/runner.py \
    --task "${TASK}" --candidate "${CANDIDATE}" --warmup 3 --repeat 1 \
    --output "${run_dir}/harness/${arm}_source_runner.json"
done

test -s "${PAIR}/reports/paired.nsys-rep"
test -s "${STOCK}/reports/stock_full.ncu-rep"
test -s "${STOCK}/reports/stock_source.ncu-rep"
test -s "${PSUM}/reports/psum_full.ncu-rep"
test -s "${PSUM}/reports/psum_source.ncu-rep"
