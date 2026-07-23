#!/usr/bin/env bash
set -euo pipefail

KH_ROOT="/home/qinhaiyan/glm52-goal-runs/14-attn_q_b_decode_packed/kernel-harness"
SGLANG_ROOT="/home/qinhaiyan/glm52-goal-runs/14-attn_q_b_decode_packed/sglang"
OUT="${KH_ROOT}/serving_native/evidence/14_attn_q_b_decode_packed/candidate_smoke_20260723d"
CANDIDATE="${KH_ROOT}/serving_native/candidates/q_b_packed_warp.py"

if [[ ! "${CUDA_VISIBLE_DEVICES:-}" =~ ^[0-3]$ ]]; then
  echo "invoke this script through with_flexible_gpu.sh" >&2
  exit 64
fi
mkdir -p "${OUT}"
exec > >(tee "${OUT}/smoke.log") 2>&1

cd "${KH_ROOT}"
export SGLANG_ROOT
export KERNEL_HARNESS_PYTHON="${KH_ROOT}/.venv/bin/python"
export PYTHONPATH="${SGLANG_ROOT}/python:${KH_ROOT}"
export PYTHONNOUSERSITE=1
export SGLANG_GLM52_OPT=0
export SGLANG_GLM52_DEEPGEMM_VARIANT="glm52-qb-sm100-packed-warp-load-v1"
export SGLANG_ENABLE_JIT_DEEPGEMM=1
export SGLANG_JIT_DEEPGEMM_PRECOMPILE=0
export SGLANG_JIT_DEEPGEMM_FAST_WARMUP=0
export DG_JIT_PRINT_COMPILER_COMMAND=1

export SGLANG_GLM52_DEEPGEMM_MANIFEST="${OUT}/overlay_runtime_manifest.json"
"${KH_ROOT}/.venv/bin/python" - \
  "${SGLANG_ROOT}/third_party/deepgemm_glm52/manifest.json" \
  "${SGLANG_GLM52_DEEPGEMM_MANIFEST}" \
  "${OUT}/jit_cache" <<'PY'
import json
import sys
from pathlib import Path

source, output, jit_cache = map(Path, sys.argv[1:])
manifest = json.loads(source.read_text())
manifest["jit_cache_dir"] = str(jit_cache.resolve())
output.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
PY

nvidia-smi --query-gpu=index,uuid,name,pci.bus_id --format=csv
"${KH_ROOT}/.venv/bin/python" \
  "${SGLANG_ROOT}/test/registered/kernels/test_glm52_opt_q_b_packed.py"

for task in linear_attn_q_b_decode_m16 linear_attn_q_b_decode_m32; do
  short="${task##*_}"
  serving_native/run.sh "${task}" \
    --candidate "${CANDIDATE}" \
    --warmup 1 \
    --repeat 1 \
    --output "${OUT}/${short}.json"
done

echo "CANDIDATE_SMOKE_COMPLETE"
