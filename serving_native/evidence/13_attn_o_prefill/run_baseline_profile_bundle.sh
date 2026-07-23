#!/usr/bin/env bash
set -euo pipefail

# Invoke this complete bundle exactly once through with_flexible_gpu.sh.  The
# three paired identity baselines, reachability trace, Nsys collection, and NCU
# collection then stay on the same scheduler-selected physical B200.
ROOT=/home/qinhaiyan/glm52-goal-runs/13-attn_o_prefill/kernel-harness
SGLANG=/home/qinhaiyan/glm52-goal-runs/13-attn_o_prefill/sglang
EVIDENCE=${ROOT}/serving_native/evidence/13_attn_o_prefill
RAW=${EVIDENCE}/baseline_20260723b
PROFILE=${ROOT}/profile/attn-o-prefill-packed-stock-20260723b
CACHE=${PROFILE}/harness/deep_gemm_lineinfo_cache
TASK=linear_attn_o_prefill_m4096
CANDIDATE=${ROOT}/serving_native/candidates/reference.py

if [[ ! "${CUDA_VISIBLE_DEVICES:-}" =~ ^[0-3]$ ]]; then
  echo "invoke this script through with_flexible_gpu.sh" >&2
  exit 64
fi
if [[ -e "${RAW}" || -e "${PROFILE}" ]]; then
  echo "refusing to reuse an existing baseline/profile directory" >&2
  exit 64
fi

mkdir -p "${RAW}"/{pairs,analysis} "${PROFILE}"/{harness,reports,analysis}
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
  serving_native/evidence/13_attn_o_prefill/capture_reachability.py \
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

# The runtime call trace also primes the exact lineinfo-enabled JIT kernel.
.venv/bin/python \
  serving_native/evidence/13_attn_o_prefill/capture_reachability.py \
  > "${RAW}/reachability_runtime.json"

for run in 1 2 3; do
  .venv/bin/python serving_native/runner.py \
    --task "${TASK}" \
    --candidate "${CANDIDATE}" \
    --warmup 5 \
    --repeat 30 \
    --output "${RAW}/pairs/identity_pair_${run}.json"
done

find "${CACHE}" -type f -print0 | sort -z | xargs -0 sha256sum \
  > "${PROFILE}/analysis/deep_gemm_lineinfo_cache.sha256"
find "${CACHE}" -type f -name '*.cubin' -print0 | sort -z \
  | while IFS= read -r -d '' cubin; do
      echo "FILE: ${cubin}"
      cuobjdump --dump-elf-symbols "${cubin}"
    done > "${PROFILE}/analysis/deep_gemm_jit_symbols.txt"
rg -q 'sm100_fp8_fp4_gemm_1d1d_impl' \
  "${PROFILE}/analysis/deep_gemm_jit_symbols.txt"

nsys profile \
  --trace=cuda,nvtx,osrt \
  --sample=none \
  --cpuctxsw=none \
  --cuda-event-trace=true \
  --stats=false \
  --force-overwrite=false \
  --output="${PROFILE}/reports/stock-m4096" \
  .venv/bin/python serving_native/runner.py \
  --task "${TASK}" \
  --candidate "${CANDIDATE}" \
  --warmup 3 \
  --repeat 3 \
  --output "${PROFILE}/harness/nsys_runner.json"

nsys export --type=sqlite --force-overwrite=false \
  --output="${PROFILE}/reports/stock-m4096.sqlite" \
  "${PROFILE}/reports/stock-m4096.nsys-rep"
nsys stats --report=cuda_gpu_trace:mangled --format=csv \
  "${PROFILE}/reports/stock-m4096.nsys-rep" \
  > "${PROFILE}/analysis/nsys_cuda_gpu_trace.csv"
nsys stats --report=cuda_gpu_kern_gb_sum:mangled --format=csv \
  "${PROFILE}/reports/stock-m4096.nsys-rep" \
  > "${PROFILE}/analysis/nsys_cuda_gpu_kern_gb_sum.csv"
nsys stats --report=cuda_kern_exec_trace:mangled --format=csv \
  "${PROFILE}/reports/stock-m4096.nsys-rep" \
  > "${PROFILE}/analysis/nsys_cuda_kern_exec_trace.csv"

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

ncu "${NCU_COMMON[@]}" \
  --set basic \
  --log-file "${PROFILE}/analysis/ncu_smoke.log" \
  --export "${PROFILE}/reports/smoke-stock-m4096" \
  .venv/bin/python serving_native/runner.py \
  --task "${TASK}" --candidate "${CANDIDATE}" --warmup 3 --repeat 1 \
  --output "${PROFILE}/harness/ncu_smoke_runner.json"

ncu "${NCU_COMMON[@]}" \
  --set full \
  --section PmSampling \
  --section PmSampling_WarpStates \
  --log-file "${PROFILE}/analysis/ncu_full.log" \
  --export "${PROFILE}/reports/full-stock-m4096" \
  .venv/bin/python serving_native/runner.py \
  --task "${TASK}" --candidate "${CANDIDATE}" --warmup 3 --repeat 1 \
  --output "${PROFILE}/harness/ncu_full_runner.json"

# NCU 2026.1 does not expose a named `source` set. Basic plus the explicit
# SourceCounters section supplies the required per-PC source/SASS samples.
ncu "${NCU_COMMON[@]}" \
  --set basic \
  --section SourceCounters \
  --log-file "${PROFILE}/analysis/ncu_source.log" \
  --export "${PROFILE}/reports/source-stock-m4096" \
  .venv/bin/python serving_native/runner.py \
  --task "${TASK}" --candidate "${CANDIDATE}" --warmup 3 --repeat 1 \
  --output "${PROFILE}/harness/ncu_source_runner.json"

MAIN_CUBIN=$(find "${CACHE}" -type f -name 'kernel.cubin' \
  -path '*kernel.sm100_fp8_fp4_gemm_1d1d*' | sort | head -1)
test -n "${MAIN_CUBIN}"
printf '%s\n' "${MAIN_CUBIN}" > "${PROFILE}/analysis/main_cubin_path.txt"
cuobjdump --dump-resource-usage "${MAIN_CUBIN}" \
  > "${PROFILE}/analysis/main_cubin_resources.txt"
cuobjdump --dump-ptx "${MAIN_CUBIN}" \
  > "${PROFILE}/analysis/main_cubin_ptx.txt"
cuobjdump --dump-sass "${MAIN_CUBIN}" \
  > "${PROFILE}/analysis/main_cubin_sass.txt"

test -s "${PROFILE}/reports/stock-m4096.nsys-rep"
test -s "${PROFILE}/reports/full-stock-m4096.ncu-rep"
test -s "${PROFILE}/reports/source-stock-m4096.ncu-rep"
test -s "${RAW}/pairs/identity_pair_1.json"
test -s "${RAW}/pairs/identity_pair_2.json"
test -s "${RAW}/pairs/identity_pair_3.json"
