#!/usr/bin/env bash
set -euo pipefail

# Invoke this script exactly once through with_flexible_gpu.sh.  All alternating
# source comparisons and both profiler arms then stay on one physical B200.
ROOT=/home/qinhaiyan/glm52-goal-runs/13-attn_o_prefill/kernel-harness
SGLANG=/home/qinhaiyan/glm52-goal-runs/13-attn_o_prefill/sglang
EVIDENCE=${ROOT}/serving_native/evidence/13_attn_o_prefill
RAW=${EVIDENCE}/production_20260723e_stage5
PROFILE=${ROOT}/profile/attn-o-prefill-packed-production-20260723e-stage5
STOCK_CACHE=${PROFILE}/harness/stock_lineinfo_cache
MANIFEST=${SGLANG}/third_party/deepgemm_glm52/manifest.json
EXPECTED_COMMIT=68e047c9a9a19f70ff10e62457ca642863f84d53
FORK_ROOT=${SGLANG}/third_party/DeepGEMM-GLM52/overlays/${EXPECTED_COMMIT}
FORK_CACHE=${FORK_ROOT}/jit_cache
FORK_INCLUDE=${FORK_ROOT}/site/deep_gemm_experimental/include
TASK=linear_attn_o_prefill_m4096
CANDIDATE=${EVIDENCE}/stage5_overlay_candidate.py

if [[ ! "${CUDA_VISIBLE_DEVICES:-}" =~ ^[0-3]$ ]]; then
  echo "invoke this script through with_flexible_gpu.sh" >&2
  exit 64
fi
if [[ -e "${RAW}" || -e "${PROFILE}" ]]; then
  echo "refusing to reuse an existing experiment/profile directory" >&2
  exit 64
fi
if [[ ! -f "${MANIFEST}" ]]; then
  echo "missing isolated overlay manifest: ${MANIFEST}" >&2
  exit 64
fi
ACTIVE_COMMIT=$(
  "${ROOT}/.venv/bin/python" -c \
    'import json,sys; print(json.load(open(sys.argv[1]))["active_commit"])' \
    "${MANIFEST}"
)
if [[ "${ACTIVE_COMMIT}" != "${EXPECTED_COMMIT}" ]]; then
  echo "wrong overlay commit: ${ACTIVE_COMMIT}" >&2
  exit 64
fi

mkdir -p "${RAW}"/pairs "${PROFILE}"/{harness,reports,analysis}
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
export SGLANG_DG_CACHE_DIR="${STOCK_CACHE}"
export DG_JIT_CACHE_DIR="${STOCK_CACHE}"
export DG_JIT_WITH_LINEINFO=1
export DG_JIT_PRINT_COMPILER_COMMAND=1
export DG_PRINT_CONFIGS=1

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

cp "${MANIFEST}" "${RAW}/overlay_manifest.json"
cp "${FORK_ROOT}/provenance.json" "${RAW}/overlay_provenance.json"
sha256sum \
  serving_native/runner.py \
  serving_native/workloads.py \
  "${CANDIDATE}" \
  "${EVIDENCE}/measure_stage5_leaf_paired.py" \
  "${EVIDENCE}/measure_stage5_region_paired.py" \
  "${SGLANG}/third_party/DeepGEMM-GLM52/csrc/jit_kernels/heuristics/sm100.hpp" \
  "${FORK_ROOT}/site/deep_gemm_experimental/_C.so" \
  > "${RAW}/source_sha256.txt"

.venv/bin/python - <<'PY' | tee "${RAW}/import_identity.txt"
import json
import os
import sys
from pathlib import Path

import deep_gemm
import torch

sglang_root = Path(os.environ["SGLANG_ROOT"])
sys.path.insert(0, str(sglang_root))
from third_party.deepgemm_glm52.loader import describe_dual

deep_gemm.set_num_sms(148)
deep_gemm.set_pdl(True)
print("python", Path(sys.executable).resolve())
print("torch", torch.__version__, Path(torch.__file__).resolve())
print("cuda", torch.version.cuda)
print("device", torch.cuda.get_device_name(0))
print("capability", torch.cuda.get_device_capability(0))
print("sms", torch.cuda.get_device_properties(0).multi_processor_count)
print("stock_pdl", deep_gemm.get_pdl())
print(json.dumps(describe_dual(), indent=2, sort_keys=True))
PY

for run in 1 2 3; do
  .venv/bin/python serving_native/runner.py \
    --task "${TASK}" \
    --candidate "${CANDIDATE}" \
    --warmup 5 \
    --repeat 30 \
    --output "${RAW}/pairs/stage5_runner_pair_${run}.json"
done

.venv/bin/python "${EVIDENCE}/measure_stage5_leaf_paired.py" \
  --warmup 5 --repeat 30 --series 3 \
  --output "${RAW}/stage5_leaf_paired.json"

.venv/bin/python "${EVIDENCE}/measure_stage5_region_paired.py" \
  --warmup 5 --repeat 30 --series 3 \
  --output "${RAW}/stage5_o_proj_region_paired.json"

nsys profile \
  --trace=cuda,nvtx,osrt \
  --sample=none \
  --cpuctxsw=none \
  --cuda-event-trace=true \
  --stats=false \
  --force-overwrite=false \
  --output="${PROFILE}/reports/stage5-m4096" \
  .venv/bin/python serving_native/runner.py \
  --task "${TASK}" \
  --candidate "${CANDIDATE}" \
  --warmup 3 \
  --repeat 3 \
  --output "${PROFILE}/harness/nsys_stage5_runner.json"

nsys stats --force-export=true \
  --report=cuda_gpu_trace:mangled --format=csv \
  "${PROFILE}/reports/stage5-m4096.nsys-rep" \
  > "${PROFILE}/analysis/nsys_cuda_gpu_trace.csv"
nsys stats --force-export=true \
  --report=cuda_gpu_kern_gb_sum:mangled --format=csv \
  "${PROFILE}/reports/stage5-m4096.nsys-rep" \
  > "${PROFILE}/analysis/nsys_cuda_gpu_kern_gb_sum.csv"
nsys stats --force-export=true \
  --report=cuda_kern_exec_trace:mangled --format=csv \
  "${PROFILE}/reports/stage5-m4096.nsys-rep" \
  > "${PROFILE}/analysis/nsys_cuda_kern_exec_trace.csv"

KERNEL_RE='regex:^_ZN9deep_gemm28sm100_fp8_fp4_gemm_1d1d_implI.*ELNS_8GemmTypeE0E.*'
SOURCE_FOLDERS=${STOCK_CACHE},${FORK_CACHE},${ROOT}/.venv/lib/python3.12/site-packages/deep_gemm/include,${FORK_INCLUDE}
NCU_COMMON=(
  --config-file 0
  --target-processes all
  --devices 0
  --replay-mode kernel
  --clock-control boost
  --cache-control all
  --kernel-name-base mangled
  --rename-kernels 0
  --launch-count 1
  --import-source 1
  --source-folders "${SOURCE_FOLDERS}"
  --kernel-name "${KERNEL_RE}"
)

# Candidate import primes the five-stage kernel once.  The runner then issues
# reference/candidate correctness, six warmup, and two timed launches.  Filtered
# launch 9 is the timed stock arm and launch 10 is the timed five-stage arm.
ncu "${NCU_COMMON[@]}" \
  --launch-skip 9 \
  --set full \
  --section PmSampling \
  --section PmSampling_WarpStates \
  --log-file "${PROFILE}/analysis/ncu_stock_full.log" \
  --export "${PROFILE}/reports/full-stock-m4096" \
  .venv/bin/python serving_native/runner.py \
  --task "${TASK}" --candidate "${CANDIDATE}" --warmup 3 --repeat 1 \
  --output "${PROFILE}/harness/ncu_stock_full_runner.json"

ncu "${NCU_COMMON[@]}" \
  --launch-skip 9 \
  --set basic \
  --section SourceCounters \
  --log-file "${PROFILE}/analysis/ncu_stock_source.log" \
  --export "${PROFILE}/reports/source-stock-m4096" \
  .venv/bin/python serving_native/runner.py \
  --task "${TASK}" --candidate "${CANDIDATE}" --warmup 3 --repeat 1 \
  --output "${PROFILE}/harness/ncu_stock_source_runner.json"

ncu "${NCU_COMMON[@]}" \
  --launch-skip 10 \
  --set full \
  --section PmSampling \
  --section PmSampling_WarpStates \
  --log-file "${PROFILE}/analysis/ncu_stage5_full.log" \
  --export "${PROFILE}/reports/full-stage5-m4096" \
  .venv/bin/python serving_native/runner.py \
  --task "${TASK}" --candidate "${CANDIDATE}" --warmup 3 --repeat 1 \
  --output "${PROFILE}/harness/ncu_stage5_full_runner.json"

ncu "${NCU_COMMON[@]}" \
  --launch-skip 10 \
  --set basic \
  --section SourceCounters \
  --log-file "${PROFILE}/analysis/ncu_stage5_source.log" \
  --export "${PROFILE}/reports/source-stage5-m4096" \
  .venv/bin/python serving_native/runner.py \
  --task "${TASK}" --candidate "${CANDIDATE}" --warmup 3 --repeat 1 \
  --output "${PROFILE}/harness/ncu_stage5_source_runner.json"

find "${STOCK_CACHE}" "${FORK_CACHE}" -type f -print0 | sort -z |
  xargs -0 sha256sum > "${PROFILE}/analysis/jit_caches.sha256"

test -s "${RAW}/pairs/stage5_runner_pair_1.json"
test -s "${RAW}/pairs/stage5_runner_pair_2.json"
test -s "${RAW}/pairs/stage5_runner_pair_3.json"
test -s "${RAW}/stage5_leaf_paired.json"
test -s "${RAW}/stage5_o_proj_region_paired.json"
test -s "${PROFILE}/reports/stage5-m4096.nsys-rep"
test -s "${PROFILE}/reports/full-stock-m4096.ncu-rep"
test -s "${PROFILE}/reports/source-stock-m4096.ncu-rep"
test -s "${PROFILE}/reports/full-stage5-m4096.ncu-rep"
test -s "${PROFILE}/reports/source-stage5-m4096.ncu-rep"

echo "stage5 source experiment bundle complete"
