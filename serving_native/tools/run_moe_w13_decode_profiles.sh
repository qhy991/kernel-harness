#!/usr/bin/env bash
# Invoke this script as the direct child of with_all_gpus_lock.sh.
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 IMMUTABLE_TAG" >&2
  exit 64
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
SGLANG="$(cd "${ROOT}/../sglang" && pwd -P)"
PY="${ROOT}/.venv/bin/python"
HARNESS="${ROOT}/serving_native/tools/profile_moe_w13_once.py"
TAG="$1"
PAIR="${ROOT}/profile/moe-w13-decode-paired-nsys-${TAG}"
NCU_RUN="${ROOT}/profile/moe-w13-decode-stock-ncu-${TAG}"
COMPARE="${ROOT}/profile/moe-w13-decode-profile-summary-${TAG}"
CACHE="${NCU_RUN}/harness/deep_gemm_lineinfo_cache"
DIRECT="${ROOT}/serving_native/candidates/moe_w13_direct_launch.py"
DIRECT_DEFAULT="${ROOT}/serving_native/candidates/moe_w13_direct_default_args.py"
REGISTRY="${ROOT}/serving_native/candidates/moe_w13_registry_integration.py"
REUSE="${ROOT}/serving_native/candidates/moe_w13_reuse_output_floor.py"
EVIDENCE="${ROOT}/serving_native/evidence/18_moe_w13_decode_scale_path"

if [[ "${CUDA_VISIBLE_DEVICES:-}" != "0,1,2,3" ]]; then
  echo "profile collection requires all-GPU wrapper ownership" >&2
  exit 64
fi
for path in "${PAIR}" "${NCU_RUN}" "${COMPARE}"; do
  if [[ -e "${path}" ]]; then
    echo "refusing to reuse profile directory: ${path}" >&2
    exit 64
  fi
done
if ! command -v nsys >/dev/null 2>&1 || ! command -v ncu >/dev/null 2>&1; then
  echo "both Nsight Systems and Nsight Compute are required" >&2
  exit 64
fi

mkdir -p \
  "${PAIR}"/{harness,reports,analysis} \
  "${NCU_RUN}"/{harness,reports,analysis} \
  "${COMPARE}"/{harness,reports,analysis} \
  "${EVIDENCE}"

export CUDA_VISIBLE_DEVICES=0
export SGLANG_ROOT="${SGLANG}"
export PYTHONPATH="${SGLANG}/python:${ROOT}:${PYTHONPATH:-}"
export PYTHONNOUSERSITE=1
export SGLANG_GLM52_OPT=0
export SGLANG_DEEPGEMM_PDL=1
export SGLANG_ENABLE_JIT_DEEPGEMM=1
export SGLANG_JIT_DEEPGEMM_PRECOMPILE=0
export SGLANG_JIT_DEEPGEMM_FAST_WARMUP=0
export SGLANG_OPT_USE_JIT_EP_ACTIVATION=1
export SGLANG_MASKED_GEMM_FAST_ACT=0
export SGLANG_OPT_FIX_MEGA_MOE_MEMORY=0
export SGLANG_OPT_SWIGLU_CLAMP_FUSION=1
export SGLANG_BLACKWELL_OVERLAP_SHARED_EXPERTS_OUTSIDE_SBO=0
export SGLANG_DEEPGEMM_ON_H20=0
export SGLANG_GLM52_OPT_HIT_FILE="${PAIR}/analysis/glm52_opt_hits.json"
export SGLANG_DG_CACHE_DIR="${CACHE}"
export DG_JIT_CACHE_DIR="${CACHE}"
export DG_JIT_WITH_LINEINFO=1
export DG_JIT_PRINT_COMPILER_COMMAND=1

LOG="${EVIDENCE}/profile_collection_${TAG}.log"
exec >"${LOG}" 2>&1
{
  echo "captured_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "kernel_harness_head=$(git -C "${ROOT}" rev-parse HEAD)"
  printf 'kernel_harness_status:\n%s\n' \
    "$(git -C "${ROOT}" status --short --untracked-files=all)"
  echo "sglang_head=$(git -C "${SGLANG}" rev-parse HEAD)"
  printf 'sglang_status:\n%s\n' \
    "$(git -C "${SGLANG}" status --short --untracked-files=all)"
  printf 'profile_tag=%s\njit_cache=%s\n' "${TAG}" "${CACHE}"
  env | rg '^(CUDA_VISIBLE_DEVICES|SGLANG_|DG_JIT_)' | sort
  for env_path in \
    "${SGLANG_GLM52_ENV_FILE:-}" \
    "/home/ubuntu/wwxq/cache/sglang/glm52_opt.env" \
    "${SGLANG}/glm52_opt/runtime.env"; do
    if [[ -z "${env_path}" ]]; then
      continue
    fi
    if [[ -f "${env_path}" ]]; then
      echo "glm52_env_source=present:${env_path}"
      sha256sum "${env_path}"
    else
      echo "glm52_env_source=absent:${env_path}"
    fi
  done
  sha256sum \
    "${ROOT}/serving_native/runner.py" \
    "${ROOT}/serving_native/workloads.py" \
    "${HARNESS}" "${DIRECT}" "${DIRECT_DEFAULT}" "${REGISTRY}" "${REUSE}" \
    "${SGLANG}/python/sglang/srt/layers/deep_gemm_wrapper/entrypoint.py" \
    "${SGLANG}/python/sglang/srt/layers/glm52_opt/moe_masked.py" \
    "${ROOT}/.venv/lib/python3.12/site-packages/deep_gemm/_C.so"
  "${PY}" "${ROOT}/testbench/bin/check_env.py"
  nvidia-smi -i 0 \
    --query-gpu=index,uuid,name,pci.bus_id,driver_version,pstate,clocks.current.sm,clocks.current.memory \
    --format=csv
  ncu --version
  nsys --version
} | tee "${COMPARE}/harness/provenance.log"

# Prime a fresh line-info JIT cache and preserve emitted symbols/resources.
for bucket in m16 m32; do
  "${PY}" "${HARNESS}" "moe_w13_grouped_decode_${bucket}" \
    --arm stock \
    --output "${NCU_RUN}/harness/cache_prime_${bucket}.json"
done
find "${CACHE}" -type f -print0 | sort -z | xargs -0 sha256sum \
  >"${NCU_RUN}/analysis/deep_gemm_lineinfo_cache.sha256"
find "${CACHE}" -type f -name '*.cubin' -print0 | sort -z \
  | while IFS= read -r -d '' cubin; do
      echo "FILE: ${cubin}"
      cuobjdump --dump-elf-symbols "${cubin}"
    done >"${NCU_RUN}/analysis/deep_gemm_jit_symbols.txt"
find "${CACHE}" -type f -name '*.cubin' -print0 | sort -z \
  | while IFS= read -r -d '' cubin; do
      echo "FILE: ${cubin}"
      cuobjdump --dump-resource-usage "${cubin}"
    done >"${NCU_RUN}/analysis/cubin_resource_usage.txt"
rg -q 'ELj4096ELj6144E.*ELNS_8GemmTypeE2E' \
  "${NCU_RUN}/analysis/deep_gemm_jit_symbols.txt"

profile_pair() {
  local bucket="$1"
  local arm="$2"
  local task="moe_w13_handoff_decode_${bucket}"
  local candidate="${DIRECT}"
  if [[ "${arm}" == "reuse" ]]; then
    candidate="${REUSE}"
  elif [[ "${arm}" == "direct_default" ]]; then
    candidate="${DIRECT_DEFAULT}"
  elif [[ "${arm}" == "registry" ]]; then
    candidate="${REGISTRY}"
  elif [[ "${arm}" == "compute_direct" ]]; then
    task="moe_compute_region_decode_${bucket}"
  fi
  local out="${PAIR}/reports/${arm}_${bucket}"
  nsys profile \
    --trace=cuda,nvtx,osrt \
    --sample=none \
    --cpuctxsw=none \
    --cuda-event-trace=true \
    --stats=false \
    --force-overwrite=false \
    --output="${out}" \
    "${PY}" "${ROOT}/serving_native/runner.py" \
    --task "${task}" --candidate "${candidate}" --warmup 3 --repeat 1 \
    --output "${PAIR}/harness/${arm}_${bucket}_runner.json"
  nsys export --type=sqlite --force-overwrite=false \
    --output="${out}.sqlite" "${out}.nsys-rep"
  nsys stats --report=cuda_gpu_trace:mangled --format=csv \
    "${out}.sqlite" >"${PAIR}/analysis/${arm}_${bucket}_cuda_gpu_trace.csv"
  nsys stats --report=cuda_kern_exec_trace:mangled --format=csv \
    "${out}.sqlite" >"${PAIR}/analysis/${arm}_${bucket}_cuda_kern_exec_trace.csv"
  nsys stats --report=cuda_gpu_kern_gb_sum:mangled --format=csv \
    "${out}.sqlite" >"${PAIR}/analysis/${arm}_${bucket}_cuda_gpu_kern_gb_sum.csv"
  nsys stats --report=cuda_api_sum --format=csv \
    "${out}.sqlite" >"${PAIR}/analysis/${arm}_${bucket}_cuda_api_sum.csv"
  nsys stats --report=cuda_api_trace --format=csv \
    "${out}.sqlite" >"${PAIR}/analysis/${arm}_${bucket}_cuda_api_trace.csv"
  nsys stats --report=nvtx_gpu_proj_trace --format=csv \
    "${out}.sqlite" >"${PAIR}/analysis/${arm}_${bucket}_nvtx_gpu_proj_trace.csv"
  nsys stats --report=nvtx_pushpop_trace --format=csv \
    "${out}.sqlite" >"${PAIR}/analysis/${arm}_${bucket}_nvtx_pushpop_trace.csv"
  nsys stats --report=nvtx_kern_sum:mangled --format=csv \
    "${out}.sqlite" >"${PAIR}/analysis/${arm}_${bucket}_nvtx_kern_sum.csv"
}

for bucket in m16 m32; do
  for arm in direct direct_default reuse registry compute_direct; do
    profile_pair "${bucket}" "${arm}"
  done
done

KERNEL_RE='regex:^_ZN9deep_gemm28sm100_fp8_fp4_gemm_1d1d_implI.*ELj4096ELj6144E.*ELNS_8GemmTypeE2E.*'
SOURCE_FOLDERS="${CACHE},${ROOT}/.venv/lib/python3.12/site-packages/deep_gemm/include"
NCU_COMMON=(
  --config-file 0
  --target-processes all
  --devices 0
  --replay-mode kernel
  --clock-control boost
  --cache-control all
  --kernel-name-base mangled
  --rename-kernels 0
  --launch-skip 3
  --launch-count 1
  --import-source 1
  --source-folders "${SOURCE_FOLDERS}"
  --kernel-name "${KERNEL_RE}"
)

for bucket in m16 m32; do
  task="moe_w13_grouped_decode_${bucket}"
  ncu "${NCU_COMMON[@]}" \
    --set basic \
    --log-file "${NCU_RUN}/analysis/stock_${bucket}_smoke.log" \
    --export "${NCU_RUN}/reports/stock_${bucket}_smoke" \
    "${PY}" "${HARNESS}" "${task}" --arm stock \
    --output "${NCU_RUN}/harness/stock_${bucket}_smoke.json"
  test -s "${NCU_RUN}/reports/stock_${bucket}_smoke.ncu-rep"
  ncu "${NCU_COMMON[@]}" \
    --set full \
    --section PmSampling \
    --section PmSampling_WarpStates \
    --log-file "${NCU_RUN}/analysis/stock_${bucket}_full.log" \
    --export "${NCU_RUN}/reports/stock_${bucket}_full" \
    "${PY}" "${HARNESS}" "${task}" --arm stock \
    --output "${NCU_RUN}/harness/stock_${bucket}_full.json"
  ncu "${NCU_COMMON[@]}" \
    --set basic \
    --section SourceCounters \
    --log-file "${NCU_RUN}/analysis/stock_${bucket}_source.log" \
    --export "${NCU_RUN}/reports/stock_${bucket}_source" \
    "${PY}" "${HARNESS}" "${task}" --arm stock \
    --output "${NCU_RUN}/harness/stock_${bucket}_source.json"
  ncu --import "${NCU_RUN}/reports/stock_${bucket}_full.ncu-rep" \
    --page details >"${NCU_RUN}/analysis/details_stock_${bucket}.txt"
done

test -s "${NCU_RUN}/reports/stock_m16_full.ncu-rep"
test -s "${NCU_RUN}/reports/stock_m16_source.ncu-rep"
test -s "${NCU_RUN}/reports/stock_m32_full.ncu-rep"
test -s "${NCU_RUN}/reports/stock_m32_source.ncu-rep"
find "${PAIR}" "${NCU_RUN}" -type f -print0 | sort -z | xargs -0 sha256sum \
  >"${COMPARE}/analysis/raw_profile_sha256.txt"
echo "profile collection complete: ${TAG}"
