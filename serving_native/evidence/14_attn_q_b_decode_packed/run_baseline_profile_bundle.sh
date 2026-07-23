#!/usr/bin/env bash
set -euo pipefail

# Invoke this complete bundle exactly once through with_flexible_gpu.sh.  All
# alternating identity pairs, synthetic ABI contrast, Nsys traces, and NCU
# collections then stay on the same scheduler-selected physical B200.
ROOT=/home/qinhaiyan/glm52-goal-runs/14-attn_q_b_decode_packed/kernel-harness
SGLANG=/home/qinhaiyan/glm52-goal-runs/14-attn_q_b_decode_packed/sglang
EVIDENCE=${ROOT}/serving_native/evidence/14_attn_q_b_decode_packed
RAW=${EVIDENCE}/baseline_20260723c
PROFILE=${ROOT}/profile/q-b-decode-packed-stock-20260723c
CACHE=${PROFILE}/harness/deep_gemm_lineinfo_cache
CANDIDATE=${ROOT}/serving_native/candidates/reference.py
TASKS=(linear_attn_q_b_decode_m16 linear_attn_q_b_decode_m32)

if [[ ! "${CUDA_VISIBLE_DEVICES:-}" =~ ^[0-3]$ ]]; then
  echo "invoke this script through with_flexible_gpu.sh" >&2
  exit 64
fi
if [[ -e "${RAW}" || -e "${PROFILE}" ]]; then
  echo "refusing to reuse an existing baseline/profile directory" >&2
  exit 64
fi

mkdir -p "${RAW}"/{pairs,synthetic} "${PROFILE}"/{harness,reports,analysis}
exec > >(tee "${RAW}/bundle.log") 2>&1

cd "${ROOT}"
export SGLANG_ROOT="${SGLANG}"
export KERNEL_HARNESS_PYTHON="${ROOT}/.venv/bin/python"
export PYTHONPATH="${SGLANG}/python:${ROOT}"
export PYTHONNOUSERSITE=1
export SGLANG_GLM52_OPT=0
export SGLANG_GLM52_OPT_PROFILE=serving_safe
export SGLANG_ENABLE_JIT_DEEPGEMM=1
export SGLANG_JIT_DEEPGEMM_PRECOMPILE=0
export SGLANG_JIT_DEEPGEMM_FAST_WARMUP=0
export SGLANG_DG_CACHE_DIR="${CACHE}"
export DG_JIT_CACHE_DIR="${CACHE}"
export DG_JIT_WITH_LINEINFO=1
export DG_JIT_PRINT_COMPILER_COMMAND=1

KH_HEAD=$(git -C "${ROOT}" rev-parse HEAD)
KH_STATUS=$(git -C "${ROOT}" status --short)
SGLANG_HEAD=$(git -C "${SGLANG}" rev-parse HEAD)
SGLANG_STATUS=$(git -C "${SGLANG}" status --short)
printf 'Kernel-Harness HEAD: %s\n' "${KH_HEAD}"
printf 'Kernel-Harness status:\n%s\n' "${KH_STATUS:-<clean>}"
printf 'SGLang HEAD: %s\n' "${SGLANG_HEAD}"
printf 'SGLang status:\n%s\n' "${SGLANG_STATUS:-<clean>}"
printf 'selected physical GPU from wrapper: %s\n' "${CUDA_VISIBLE_DEVICES}"
nvidia-smi -i "${CUDA_VISIBLE_DEVICES}" \
  --query-gpu=index,uuid,name,pci.bus_id,clocks.current.sm,clocks.current.memory,pstate,power.draw \
  --format=csv,noheader | tee "${RAW}/gpu_identity.csv"
nvidia-smi topo -m | tee "${RAW}/topology.txt"
ncu --version | tee "${RAW}/ncu_version.txt"
nsys --version | tee "${RAW}/nsys_version.txt"
.venv/bin/python testbench/bin/check_env.py | tee "${RAW}/check_env.txt"

sha256sum \
  serving_native/runner.py \
  serving_native/workloads.py \
  serving_native/candidates/reference.py \
  serving_native/evidence/14_attn_q_b_decode_packed/capture_reachability.py \
  "${SGLANG}/python/sglang/srt/models/deepseek_v2.py" \
  "${SGLANG}/python/sglang/srt/models/deepseek_common/attention_forward_methods/forward_mla.py" \
  "${SGLANG}/python/sglang/srt/layers/linear.py" \
  "${SGLANG}/python/sglang/srt/layers/quantization/fp8.py" \
  "${SGLANG}/python/sglang/srt/layers/quantization/fp8_utils.py" \
  "${SGLANG}/python/sglang/kernels/ops/quantization/fp8_kernel.py" \
  > "${RAW}/source_sha256.txt"

.venv/bin/python - <<'PY' | tee "${RAW}/import_identity.txt"
from pathlib import Path
import deep_gemm
import sglang
import torch
print("python", Path(__import__("sys").executable).resolve())
print("torch", torch.__version__, Path(torch.__file__).resolve())
print("sglang", Path(sglang.__file__).resolve())
print("deep_gemm", Path(deep_gemm.__file__).resolve())
print("cuda", torch.version.cuda)
print("device", torch.cuda.get_device_name(0))
print("capability", torch.cuda.get_device_capability(0))
print("sms", torch.cuda.get_device_properties(0).multi_processor_count)
print("deep_gemm_num_sms", deep_gemm.get_num_sms())
PY

# The runtime trace primes both exact lineinfo-enabled JIT specializations and
# proves the production tagging, packed ABI, stream, and graph behavior.
DG_JIT_PRINT_COMPILER_COMMAND=0 .venv/bin/python \
  serving_native/evidence/14_attn_q_b_decode_packed/capture_reachability.py \
  > "${RAW}/reachability_runtime.json"

for task in "${TASKS[@]}"; do
  short=${task##*_}
  for run in 1 2 3; do
    .venv/bin/python serving_native/runner.py \
      --task "${task}" \
      --candidate "${CANDIDATE}" \
      --warmup 5 \
      --repeat 30 \
      --output "${RAW}/pairs/${short}_identity_pair_${run}.json"
  done
done

# The frozen task deliberately uses f32 scales.  Its exit 1 ("correct, no
# speedup") is expected for the identity candidate and is preserved as ABI-gap
# evidence; exits 2/3 remain fatal.
set +e
testbench/tasks/glm52/q_b_decode/run.sh --repeat 10 \
  > >(tee "${RAW}/synthetic/f32_task_stdout.log") 2>&1
SYNTHETIC_RC=$?
set -e
printf '%s\n' "${SYNTHETIC_RC}" > "${RAW}/synthetic/exit_code.txt"
if [[ "${SYNTHETIC_RC}" -gt 1 ]]; then
  echo "synthetic frozen task failed with exit ${SYNTHETIC_RC}" >&2
  exit "${SYNTHETIC_RC}"
fi

find "${CACHE}" -type f -print0 | sort -z | xargs -0 sha256sum \
  > "${PROFILE}/analysis/deep_gemm_lineinfo_cache.sha256"
find "${CACHE}" -type f -name '*.cubin' -print0 | sort -z \
  | while IFS= read -r -d '' cubin; do
      echo "FILE: ${cubin}"
      cuobjdump --dump-elf-symbols "${cubin}"
    done > "${PROFILE}/analysis/deep_gemm_jit_symbols.txt"
rg -q 'sm100_fp8_fp4_gemm_1d1d_impl' \
  "${PROFILE}/analysis/deep_gemm_jit_symbols.txt"

for task in "${TASKS[@]}"; do
  short=${task##*_}
  nsys profile \
    --trace=cuda,nvtx,osrt \
    --sample=none \
    --cpuctxsw=none \
    --cuda-event-trace=true \
    --stats=false \
    --force-overwrite=false \
    --output="${PROFILE}/reports/stock-${short}" \
    .venv/bin/python serving_native/runner.py \
    --task "${task}" \
    --candidate "${CANDIDATE}" \
    --warmup 3 \
    --repeat 3 \
    --output "${PROFILE}/harness/nsys_${short}_runner.json"

  nsys export --type=sqlite --force-overwrite=true \
    --output="${PROFILE}/reports/stock-${short}.sqlite" \
    "${PROFILE}/reports/stock-${short}.nsys-rep"
  nsys stats --force-export=true --report=cuda_gpu_trace:mangled --format=csv \
    "${PROFILE}/reports/stock-${short}.nsys-rep" \
    > "${PROFILE}/analysis/nsys_cuda_gpu_trace_${short}.csv"
  nsys stats --force-export=true --report=cuda_gpu_kern_gb_sum:mangled --format=csv \
    "${PROFILE}/reports/stock-${short}.nsys-rep" \
    > "${PROFILE}/analysis/nsys_cuda_gpu_kern_gb_sum_${short}.csv"
  nsys stats --force-export=true --report=cuda_kern_exec_trace:mangled --format=csv \
    "${PROFILE}/reports/stock-${short}.nsys-rep" \
    > "${PROFILE}/analysis/nsys_cuda_kern_exec_trace_${short}.csv"
done

KERNEL_RE='regex:^_ZN9deep_gemm28sm100_fp8_fp4_gemm_1d1d_implI.*ELNS_8GemmTypeE0E.*'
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
  --launch-skip 8
  --launch-count 1
  --import-source 1
  --source-folders "${SOURCE_FOLDERS}"
  --kernel-name "${KERNEL_RE}"
)

for task in "${TASKS[@]}"; do
  short=${task##*_}
  ncu "${NCU_COMMON[@]}" \
    --set basic \
    --log-file "${PROFILE}/analysis/ncu_smoke_${short}.log" \
    --export "${PROFILE}/reports/smoke-stock-${short}" \
    .venv/bin/python serving_native/runner.py \
    --task "${task}" --candidate "${CANDIDATE}" --warmup 3 --repeat 1 \
    --output "${PROFILE}/harness/ncu_smoke_${short}_runner.json"

  ncu "${NCU_COMMON[@]}" \
    --set full \
    --section PmSampling \
    --section PmSampling_WarpStates \
    --log-file "${PROFILE}/analysis/ncu_full_${short}.log" \
    --export "${PROFILE}/reports/full-stock-${short}" \
    .venv/bin/python serving_native/runner.py \
    --task "${task}" --candidate "${CANDIDATE}" --warmup 3 --repeat 1 \
    --output "${PROFILE}/harness/ncu_full_${short}_runner.json"

  # NCU 2026.1 has no named source set.  Basic plus SourceCounters supplies
  # the required per-PC source/SASS samples.
  ncu "${NCU_COMMON[@]}" \
    --set basic \
    --section SourceCounters \
    --log-file "${PROFILE}/analysis/ncu_source_${short}.log" \
    --export "${PROFILE}/reports/source-stock-${short}" \
    .venv/bin/python serving_native/runner.py \
    --task "${task}" --candidate "${CANDIDATE}" --warmup 3 --repeat 1 \
    --output "${PROFILE}/harness/ncu_source_${short}_runner.json"

  ncu --import "${PROFILE}/reports/full-stock-${short}.ncu-rep" --page details \
    > "${PROFILE}/analysis/details_stock_${short}.txt"
  ncu --import "${PROFILE}/reports/full-stock-${short}.ncu-rep" --page raw --csv \
    > "${PROFILE}/analysis/raw_stock_${short}.csv"
  ncu --import "${PROFILE}/reports/source-stock-${short}.ncu-rep" --page source \
    > "${PROFILE}/analysis/source_stock_${short}.txt"
done

find "${CACHE}" -type f -name 'kernel.cubin' -print0 | sort -z \
  | while IFS= read -r -d '' cubin; do
      echo "FILE: ${cubin}"
      cuobjdump --dump-resource-usage "${cubin}"
    done > "${PROFILE}/analysis/jit_cubin_resources.txt"
find "${CACHE}" -type f -name 'kernel.cubin' -print0 | sort -z \
  | while IFS= read -r -d '' cubin; do
      echo "FILE: ${cubin}"
      cuobjdump --dump-ptx "${cubin}"
    done > "${PROFILE}/analysis/jit_cubin_ptx.txt"
find "${CACHE}" -type f -name 'kernel.cubin' -print0 | sort -z \
  | while IFS= read -r -d '' cubin; do
      echo "FILE: ${cubin}"
      cuobjdump --dump-sass "${cubin}"
    done > "${PROFILE}/analysis/jit_cubin_sass.txt"

for task in "${TASKS[@]}"; do
  short=${task##*_}
  test -s "${PROFILE}/reports/stock-${short}.nsys-rep"
  test -s "${PROFILE}/reports/full-stock-${short}.ncu-rep"
  test -s "${PROFILE}/reports/source-stock-${short}.ncu-rep"
  for run in 1 2 3; do
    test -s "${RAW}/pairs/${short}_identity_pair_${run}.json"
  done
done
test -s "${RAW}/reachability_runtime.json"
echo "BASELINE_PROFILE_BUNDLE_COMPLETE"
