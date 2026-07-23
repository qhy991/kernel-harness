#!/usr/bin/env bash
set -euo pipefail

# One wrapper invocation owns every alternating series and every profiler
# collection so exact/dynamic and static-NK experiments stay on one B200.
KH_ROOT="/home/qinhaiyan/glm52-goal-runs/14-attn_q_b_decode_packed/kernel-harness"
SGLANG_ROOT="/home/qinhaiyan/glm52-goal-runs/14-attn_q_b_decode_packed/sglang"
OUT="${KH_ROOT}/serving_native/evidence/14_attn_q_b_decode_packed/packed_experiment_20260723a"
PROFILE="${KH_ROOT}/profile/q-b-decode-packed-candidate-20260723a"
OVERLAY_SOURCE="${SGLANG_ROOT}/third_party/deepgemm_glm52/manifest.json"
EXACT="${KH_ROOT}/serving_native/candidates/q_b_packed_warp.py"
STATIC_NK="${KH_ROOT}/serving_native/candidates/q_b_packed_warp_static_nk.py"
TASKS=(linear_attn_q_b_decode_m16 linear_attn_q_b_decode_m32)

if [[ ! "${CUDA_VISIBLE_DEVICES:-}" =~ ^[0-3]$ ]]; then
  echo "invoke this script through with_flexible_gpu.sh" >&2
  exit 64
fi
if [[ -e "${OUT}" || -e "${PROFILE}" ]]; then
  echo "refusing to reuse an existing experiment/profile directory" >&2
  exit 64
fi
mkdir -p "${OUT}"/{pairs,nsys_runner,ncu_runner} \
  "${PROFILE}"/{reports,analysis}
exec > >(tee "${OUT}/bundle.log") 2>&1

cd "${KH_ROOT}"
export SGLANG_ROOT
export KERNEL_HARNESS_PYTHON="${KH_ROOT}/.venv/bin/python"
export PYTHONPATH="${SGLANG_ROOT}/python:${KH_ROOT}"
export PYTHONNOUSERSITE=1
export SGLANG_GLM52_OPT=0
export SGLANG_GLM52_OPT_PROFILE=serving_safe
export SGLANG_GLM52_DEEPGEMM_VARIANT="glm52-qb-sm100-packed-warp-load-v1"
export SGLANG_ENABLE_JIT_DEEPGEMM=1
export SGLANG_JIT_DEEPGEMM_PRECOMPILE=0
export SGLANG_JIT_DEEPGEMM_FAST_WARMUP=0
export DG_JIT_WITH_LINEINFO=1
export DG_JIT_PRINT_COMPILER_COMMAND=0
export SGLANG_GLM52_DEEPGEMM_MANIFEST="${OUT}/overlay_runtime_manifest.json"

"${KH_ROOT}/.venv/bin/python" - \
  "${OVERLAY_SOURCE}" "${SGLANG_GLM52_DEEPGEMM_MANIFEST}" \
  "${OUT}/jit_cache" <<'PY'
import json
import sys
from pathlib import Path

source, output, jit_cache = map(Path, sys.argv[1:])
manifest = json.loads(source.read_text())
manifest["jit_cache_dir"] = str(jit_cache.resolve())
output.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
PY

date --iso-8601=seconds | tee "${OUT}/timestamp.txt"
printf 'CUDA_VISIBLE_DEVICES=%s\n' "${CUDA_VISIBLE_DEVICES}" | tee "${OUT}/gpu_selection.txt"
nvidia-smi -i "${CUDA_VISIBLE_DEVICES}" \
  --query-gpu=index,uuid,name,pci.bus_id,clocks.current.sm,clocks.current.memory,pstate,power.draw \
  --format=csv,noheader | tee "${OUT}/gpu_identity.csv"
nvidia-smi topo -m | tee "${OUT}/topology.txt"
ncu --version | tee "${OUT}/ncu_version.txt"
nsys --version | tee "${OUT}/nsys_version.txt"
"${KH_ROOT}/.venv/bin/python" testbench/bin/check_env.py \
  | tee "${OUT}/check_env.txt"

{
  echo "Kernel-Harness $(git -C "${KH_ROOT}" rev-parse HEAD)"
  git -C "${KH_ROOT}" status --short
  echo "SGLang $(git -C "${SGLANG_ROOT}" rev-parse HEAD)"
  git -C "${SGLANG_ROOT}" status --short
} > "${OUT}/git_provenance.txt"
sha256sum \
  "${EXACT}" \
  "${STATIC_NK}" \
  "${SGLANG_ROOT}/python/sglang/srt/layers/glm52_opt/experimental_deepgemm.py" \
  "${SGLANG_ROOT}/python/sglang/srt/layers/glm52_opt/fp8_gemm.py" \
  "${SGLANG_ROOT}/third_party/DeepGEMM-GLM52/csrc/apis/gemm.hpp" \
  "${SGLANG_ROOT}/third_party/DeepGEMM-GLM52/csrc/jit_kernels/impls/sm100_fp8_fp4_gemm_1d1d.hpp" \
  "${SGLANG_ROOT}/third_party/DeepGEMM-GLM52/csrc/tvm_ffi_api.cpp" \
  "${SGLANG_ROOT}/third_party/DeepGEMM-GLM52/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh" \
  "${SGLANG_ROOT}/third_party/DeepGEMM-GLM52/sgl_deep_gemm/__init__.py" \
  > "${OUT}/source_sha256.txt"

"${KH_ROOT}/.venv/bin/python" \
  "${SGLANG_ROOT}/test/registered/kernels/test_glm52_opt_q_b_packed.py" \
  | tee "${OUT}/routing_unittest.txt"

# Three independent paired series per M and variant. Each series itself
# alternates reference/candidate order; compilation occurs during correctness,
# before timed warmups.
for variant in exact static_nk; do
  if [[ "${variant}" == exact ]]; then
    candidate="${EXACT}"
  else
    candidate="${STATIC_NK}"
  fi
  for task in "${TASKS[@]}"; do
    short="${task##*_}"
    for series in 1 2 3; do
      serving_native/run.sh "${task}" \
        --candidate "${candidate}" \
        --warmup 10 \
        --repeat 100 \
        --output "${OUT}/pairs/${variant}_${short}_${series}.json"
    done
  done
done

# Nsys retains both reference and candidate launches in the same process; the
# extra packed-warp template bool identifies the candidate symbol.
for variant in exact static_nk; do
  if [[ "${variant}" == exact ]]; then
    candidate="${EXACT}"
  else
    candidate="${STATIC_NK}"
  fi
  for task in "${TASKS[@]}"; do
    short="${task##*_}"
    nsys profile \
      --trace=cuda,nvtx,osrt \
      --sample=none \
      --cpuctxsw=none \
      --cuda-event-trace=true \
      --stats=false \
      --force-overwrite=false \
      --output="${PROFILE}/reports/${variant}-${short}" \
      "${KH_ROOT}/.venv/bin/python" serving_native/runner.py \
      --task "${task}" \
      --candidate "${candidate}" \
      --warmup 5 \
      --repeat 5 \
      --output "${OUT}/nsys_runner/${variant}_${short}.json"

    nsys stats --force-export=true --report=cuda_gpu_trace:mangled --format=csv \
      "${PROFILE}/reports/${variant}-${short}.nsys-rep" \
      > "${PROFILE}/analysis/nsys_gpu_trace_${variant}_${short}.csv"
    nsys stats --force-export=true --report=cuda_gpu_kern_gb_sum:mangled --format=csv \
      "${PROFILE}/reports/${variant}-${short}.nsys-rep" \
      > "${PROFILE}/analysis/nsys_kernel_sum_${variant}_${short}.csv"
  done
done

CANDIDATE_KERNEL_RE='regex:^_ZN9deep_gemm28sm100_fp8_fp4_gemm_1d1d_implI.*ELNS_8GemmTypeE0ELb0ELb0ELb1ELb0EN7cutlass.*'
SOURCE_FOLDERS="${OUT}/jit_cache,${SGLANG_ROOT}/third_party/DeepGEMM-GLM52/overlays/bad3d7b363dd93913bb30944035fc4fb47621d19/site/deep_gemm_experimental/include"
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
  --kernel-name "${CANDIDATE_KERNEL_RE}"
)

# Filter smoke before expensive replay.
ncu "${NCU_COMMON[@]}" \
  --set basic \
  --log-file "${PROFILE}/analysis/ncu_smoke_exact_m16.log" \
  --export "${PROFILE}/reports/smoke-exact-m16" \
  "${KH_ROOT}/.venv/bin/python" serving_native/runner.py \
  --task linear_attn_q_b_decode_m16 \
  --candidate "${EXACT}" --warmup 3 --repeat 1 \
  --output "${OUT}/ncu_runner/smoke_exact_m16.json"
test -s "${PROFILE}/reports/smoke-exact-m16.ncu-rep"

for variant in exact static_nk; do
  if [[ "${variant}" == exact ]]; then
    candidate="${EXACT}"
  else
    candidate="${STATIC_NK}"
  fi
  for task in "${TASKS[@]}"; do
    short="${task##*_}"
    ncu "${NCU_COMMON[@]}" \
      --set full \
      --section PmSampling \
      --section PmSampling_WarpStates \
      --log-file "${PROFILE}/analysis/ncu_full_${variant}_${short}.log" \
      --export "${PROFILE}/reports/full-${variant}-${short}" \
      "${KH_ROOT}/.venv/bin/python" serving_native/runner.py \
      --task "${task}" --candidate "${candidate}" --warmup 3 --repeat 1 \
      --output "${OUT}/ncu_runner/full_${variant}_${short}.json"

    ncu "${NCU_COMMON[@]}" \
      --set basic \
      --section SourceCounters \
      --log-file "${PROFILE}/analysis/ncu_source_${variant}_${short}.log" \
      --export "${PROFILE}/reports/source-${variant}-${short}" \
      "${KH_ROOT}/.venv/bin/python" serving_native/runner.py \
      --task "${task}" --candidate "${candidate}" --warmup 3 --repeat 1 \
      --output "${OUT}/ncu_runner/source_${variant}_${short}.json"

    ncu --import "${PROFILE}/reports/full-${variant}-${short}.ncu-rep" \
      --page details > "${PROFILE}/analysis/details_${variant}_${short}.txt"
    ncu --import "${PROFILE}/reports/full-${variant}-${short}.ncu-rep" \
      --page raw --csv > "${PROFILE}/analysis/raw_${variant}_${short}.csv"
    ncu --import "${PROFILE}/reports/source-${variant}-${short}.ncu-rep" \
      --page source > "${PROFILE}/analysis/source_${variant}_${short}.txt"
  done
done

find "${OUT}/jit_cache" -type f -name 'kernel.cu' -print0 | sort -z \
  | xargs -0 sha256sum > "${PROFILE}/analysis/jit_sources.sha256"
find "${OUT}/jit_cache" -type f -name 'kernel.cubin' -print0 | sort -z \
  | while IFS= read -r -d '' cubin; do
      echo "FILE: ${cubin}"
      cuobjdump --dump-resource-usage "${cubin}"
    done > "${PROFILE}/analysis/jit_resources.txt"
find "${OUT}/jit_cache" -type f -name 'kernel.cubin' -print0 | sort -z \
  | while IFS= read -r -d '' cubin; do
      echo "FILE: ${cubin}"
      cuobjdump --dump-sass "${cubin}"
    done > "${PROFILE}/analysis/jit_sass.txt"
find "${OUT}/jit_cache" -type f -name 'kernel.cubin' -print0 | sort -z \
  | while IFS= read -r -d '' cubin; do
      echo "FILE: ${cubin}"
      cuobjdump --dump-ptx "${cubin}"
    done > "${PROFILE}/analysis/jit_ptx.txt"

for expected in \
  "${OUT}/pairs/exact_m16_1.json" \
  "${OUT}/pairs/exact_m32_1.json" \
  "${OUT}/pairs/static_nk_m16_1.json" \
  "${OUT}/pairs/static_nk_m32_1.json" \
  "${PROFILE}/reports/full-exact-m16.ncu-rep" \
  "${PROFILE}/reports/full-static_nk-m32.ncu-rep"; do
  test -s "${expected}"
done
echo "PACKED_EXPERIMENT_BUNDLE_COMPLETE"
