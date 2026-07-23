#!/usr/bin/env bash
set -euo pipefail

# Invoke this complete bundle exactly once through with_flexible_gpu.sh.  The
# production-PDL baselines, supported-config sweep, containing-region series,
# Nsys trace, and NCU reports then stay on one scheduler-selected physical B200.
ROOT=/home/qinhaiyan/glm52-goal-runs/13-attn_o_prefill/kernel-harness
SGLANG=/home/qinhaiyan/glm52-goal-runs/13-attn_o_prefill/sglang
EVIDENCE=${ROOT}/serving_native/evidence/13_attn_o_prefill
RAW=${EVIDENCE}/production_20260723d
PROFILE=${ROOT}/profile/attn-o-prefill-packed-production-20260723d
CACHE=${PROFILE}/harness/deep_gemm_lineinfo_cache
TASK=linear_attn_o_prefill_m4096
CANDIDATE=${EVIDENCE}/production_reference.py
DISPATCH_CANDIDATE=${EVIDENCE}/optimized_dispatch_candidate.py

if [[ ! "${CUDA_VISIBLE_DEVICES:-}" =~ ^[0-3]$ ]]; then
  echo "invoke this script through with_flexible_gpu.sh" >&2
  exit 64
fi
if [[ -e "${RAW}" || -e "${PROFILE}" ]]; then
  echo "refusing to reuse an existing production/profile directory" >&2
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
export SGLANG_DEEPGEMM_PDL=1
export SGLANG_ENABLE_JIT_DEEPGEMM=1
export SGLANG_JIT_DEEPGEMM_PRECOMPILE=0
export SGLANG_JIT_DEEPGEMM_FAST_WARMUP=0
export SGLANG_DG_CACHE_DIR="${CACHE}"
export DG_JIT_CACHE_DIR="${CACHE}"
export DG_JIT_WITH_LINEINFO=1
export DG_JIT_PRINT_COMPILER_COMMAND=1
export DG_PRINT_CONFIGS=1
export SGLANG_GLM52_OPT_HIT_FILE="${RAW}/dispatcher_hits.json"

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
  "${CANDIDATE}" \
  "${DISPATCH_CANDIDATE}" \
  "${EVIDENCE}/capture_reachability.py" \
  "${EVIDENCE}/measure_o_proj_region.py" \
  "${EVIDENCE}/measure_o_proj_region_paired.py" \
  "${EVIDENCE}/measure_packed_configs.py" \
  "${SGLANG}/python/sglang/srt/models/deepseek_v2.py" \
  "${SGLANG}/python/sglang/srt/models/deepseek_common/attention_forward_methods/forward_mla.py" \
  "${SGLANG}/python/sglang/srt/layers/linear.py" \
  "${SGLANG}/python/sglang/srt/layers/quantization/fp8.py" \
  "${SGLANG}/python/sglang/srt/layers/quantization/fp8_utils.py" \
  "${SGLANG}/python/sglang/kernels/ops/quantization/fp8_kernel.py" \
  "${SGLANG}/python/sglang/srt/layers/deep_gemm_wrapper/entrypoint.py" \
  "${SGLANG}/python/sglang/srt/environ.py" \
  > "${RAW}/source_sha256.txt"

.venv/bin/python - <<'PY' | tee "${RAW}/import_identity.txt"
from pathlib import Path
import deep_gemm
import sglang
import torch
deep_gemm.set_pdl(True)
print("python", Path(__import__("sys").executable).resolve())
print("torch", torch.__version__, Path(torch.__file__).resolve())
print("sglang", Path(sglang.__file__).resolve())
print("deep_gemm", Path(deep_gemm.__file__).resolve())
print("cuda", torch.version.cuda)
print("device", torch.cuda.get_device_name(0))
print("capability", torch.cuda.get_device_capability(0))
print("sms", torch.cuda.get_device_properties(0).multi_processor_count)
print("deep_gemm_num_sms", deep_gemm.get_num_sms())
print("deep_gemm_pdl", deep_gemm.get_pdl())
PY

# This exact Fp8LinearMethod runtime trace also primes the lineinfo JIT kernel.
.venv/bin/python "${EVIDENCE}/capture_reachability.py" \
  > "${RAW}/reachability_runtime.json"

for run in 1 2 3; do
  .venv/bin/python serving_native/runner.py \
    --task "${TASK}" \
    --candidate "${CANDIDATE}" \
    --warmup 5 \
    --repeat 30 \
    --output "${RAW}/pairs/identity_pair_${run}.json"
done

for run in 1 2 3; do
  .venv/bin/python serving_native/runner.py \
    --task "${TASK}" \
    --candidate "${DISPATCH_CANDIDATE}" \
    --warmup 5 \
    --repeat 30 \
    --output "${RAW}/pairs/dispatcher_pair_${run}.json"
done

.venv/bin/python "${EVIDENCE}/measure_o_proj_region.py" \
  --warmup 5 --repeat 30 --series 3 \
  --output "${RAW}/o_proj_apply_region.json"

.venv/bin/python "${EVIDENCE}/measure_o_proj_region_paired.py" \
  --warmup 5 --repeat 30 --series 3 \
  --output "${RAW}/o_proj_apply_region_paired.json"

.venv/bin/python "${EVIDENCE}/measure_packed_configs.py" \
  --warmup 5 --repeat 30 \
  --output "${RAW}/supported_config_sweep.json"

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
  --output="${PROFILE}/reports/production-m4096" \
  .venv/bin/python serving_native/runner.py \
  --task "${TASK}" \
  --candidate "${CANDIDATE}" \
  --warmup 3 \
  --repeat 3 \
  --output "${PROFILE}/harness/nsys_runner.json"

nsys export --type=sqlite --force-overwrite=false \
  --output="${PROFILE}/reports/production-m4096.sqlite" \
  "${PROFILE}/reports/production-m4096.nsys-rep"
nsys stats --report=cuda_gpu_trace:mangled --format=csv \
  --force-export=true \
  "${PROFILE}/reports/production-m4096.nsys-rep" \
  > "${PROFILE}/analysis/nsys_cuda_gpu_trace.csv"
nsys stats --report=cuda_gpu_kern_gb_sum:mangled --format=csv \
  --force-export=true \
  "${PROFILE}/reports/production-m4096.nsys-rep" \
  > "${PROFILE}/analysis/nsys_cuda_gpu_kern_gb_sum.csv"
nsys stats --report=cuda_kern_exec_trace:mangled --format=csv \
  --force-export=true \
  "${PROFILE}/reports/production-m4096.nsys-rep" \
  > "${PROFILE}/analysis/nsys_cuda_kern_exec_trace.csv"

nsys profile \
  --trace=cuda,nvtx,osrt \
  --sample=none \
  --cpuctxsw=none \
  --cuda-event-trace=true \
  --stats=false \
  --force-overwrite=false \
  --output="${PROFILE}/reports/dispatcher-m4096" \
  .venv/bin/python serving_native/runner.py \
  --task "${TASK}" \
  --candidate "${DISPATCH_CANDIDATE}" \
  --warmup 3 \
  --repeat 3 \
  --output "${PROFILE}/harness/nsys_dispatcher_runner.json"
nsys stats --force-export=true \
  --report=cuda_gpu_trace:mangled --format=csv \
  "${PROFILE}/reports/dispatcher-m4096.nsys-rep" \
  > "${PROFILE}/analysis/nsys_dispatcher_cuda_gpu_trace.csv"
nsys stats --force-export=true \
  --report=cuda_gpu_kern_gb_sum:mangled --format=csv \
  "${PROFILE}/reports/dispatcher-m4096.nsys-rep" \
  > "${PROFILE}/analysis/nsys_dispatcher_cuda_gpu_kern_gb_sum.csv"
nsys stats --force-export=true \
  --report=cuda_kern_exec_trace:mangled --format=csv \
  "${PROFILE}/reports/dispatcher-m4096.nsys-rep" \
  > "${PROFILE}/analysis/nsys_dispatcher_cuda_kern_exec_trace.csv"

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
  --export "${PROFILE}/reports/smoke-production-m4096" \
  .venv/bin/python serving_native/runner.py \
  --task "${TASK}" --candidate "${CANDIDATE}" --warmup 3 --repeat 1 \
  --output "${PROFILE}/harness/ncu_smoke_runner.json"

ncu "${NCU_COMMON[@]}" \
  --set full \
  --section PmSampling \
  --section PmSampling_WarpStates \
  --log-file "${PROFILE}/analysis/ncu_full.log" \
  --export "${PROFILE}/reports/full-production-m4096" \
  .venv/bin/python serving_native/runner.py \
  --task "${TASK}" --candidate "${CANDIDATE}" --warmup 3 --repeat 1 \
  --output "${PROFILE}/harness/ncu_full_runner.json"

ncu "${NCU_COMMON[@]}" \
  --set basic \
  --section SourceCounters \
  --log-file "${PROFILE}/analysis/ncu_source.log" \
  --export "${PROFILE}/reports/source-production-m4096" \
  .venv/bin/python serving_native/runner.py \
  --task "${TASK}" --candidate "${CANDIDATE}" --warmup 3 --repeat 1 \
  --output "${PROFILE}/harness/ncu_source_runner.json"

# The paired runner launches the timed reference first and the timed dispatcher
# second after eight correctness/warmup launches.  Skip nine to select the
# candidate kernel for a like-for-like profiler delta.
NCU_CANDIDATE_COMMON=("${NCU_COMMON[@]}")
NCU_CANDIDATE_COMMON[17]=9
ncu "${NCU_CANDIDATE_COMMON[@]}" \
  --set full \
  --section PmSampling \
  --section PmSampling_WarpStates \
  --log-file "${PROFILE}/analysis/ncu_dispatcher_full.log" \
  --export "${PROFILE}/reports/full-dispatcher-m4096" \
  .venv/bin/python serving_native/runner.py \
  --task "${TASK}" --candidate "${DISPATCH_CANDIDATE}" --warmup 3 --repeat 1 \
  --output "${PROFILE}/harness/ncu_dispatcher_full_runner.json"

ncu "${NCU_CANDIDATE_COMMON[@]}" \
  --set basic \
  --section SourceCounters \
  --log-file "${PROFILE}/analysis/ncu_dispatcher_source.log" \
  --export "${PROFILE}/reports/source-dispatcher-m4096" \
  .venv/bin/python serving_native/runner.py \
  --task "${TASK}" --candidate "${DISPATCH_CANDIDATE}" --warmup 3 --repeat 1 \
  --output "${PROFILE}/harness/ncu_dispatcher_source_runner.json"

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

test -s "${PROFILE}/reports/production-m4096.nsys-rep"
test -s "${PROFILE}/reports/full-production-m4096.ncu-rep"
test -s "${PROFILE}/reports/source-production-m4096.ncu-rep"
test -s "${PROFILE}/reports/full-dispatcher-m4096.ncu-rep"
test -s "${PROFILE}/reports/source-dispatcher-m4096.ncu-rep"
test -s "${RAW}/pairs/identity_pair_1.json"
test -s "${RAW}/pairs/identity_pair_2.json"
test -s "${RAW}/pairs/identity_pair_3.json"
test -s "${RAW}/pairs/dispatcher_pair_1.json"
test -s "${RAW}/pairs/dispatcher_pair_2.json"
test -s "${RAW}/pairs/dispatcher_pair_3.json"
test -s "${RAW}/o_proj_apply_region.json"
test -s "${RAW}/o_proj_apply_region_paired.json"
test -s "${RAW}/supported_config_sweep.json"
