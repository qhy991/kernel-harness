#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
SGLANG_ROOT="$(cd "${ROOT}/.." && pwd)/sglang"
PY="${ROOT}/.venv/bin/python"
HERE="${ROOT}/profile/indexer-wk-weights-decode-one-sm-20260730"
OUT="${HERE}/artifacts/a0"

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "run_stock_a0.sh must run inside with_flexible_gpu.sh" >&2
  exit 3
fi
if [[ ! -x "${PY}" ]]; then
  echo "missing task Python: ${PY}" >&2
  exit 3
fi

available_kib="$(df -Pk "${ROOT}" | awk 'NR == 2 {print $4}')"
if (( available_kib < 8 * 1024 * 1024 )); then
  echo "less than 8 GiB free; refusing new profiler artifacts" >&2
  exit 3
fi

export SGLANG_ROOT
export PYTHONPATH="${SGLANG_ROOT}/python:${ROOT}:${PYTHONPATH:-}"
export SGLANG_GLM52_OPT=0
export SGLANG_GLM52_OPT_PROFILE=serving_safe
mkdir -p "${OUT}"

for m in 16 32; do
  for mode in eager cuda_graph; do
    "${PY}" "${HERE}/harness/audit_stock_boundaries.py" \
      --m "${m}" \
      --mode "${mode}" \
      --pairs 50 \
      --output "${OUT}/m${m}.stock.${mode}.json"
  done
done

nsys profile \
  --trace=cuda,nvtx,osrt \
  --sample=none \
  --cpuctxsw=none \
  --force-overwrite=true \
  --output="${OUT}/task11_stock_regions" \
  "${PY}" "${HERE}/harness/profile_stock_regions.py" \
    --output "${OUT}/task11_stock_regions.manifest.json"

nsys stats \
  --force-export=true \
  --force-overwrite=true \
  --report cuda_gpu_kern_gb_sum \
  --report cuda_gpu_trace \
  --report nvtx_gpu_proj_trace \
  --format csv \
  --output "${OUT}/task11_stock_regions_stats" \
  "${OUT}/task11_stock_regions.nsys-rep"

for m in 16 32; do
  ncu \
    --target-processes all \
    --profile-from-start off \
    --kernel-name-base function \
    --kernel-name "regex:nvjet_sm100.*|.*splitKreduce_kernel.*" \
    --launch-count 2 \
    --clock-control base \
    --import-sass yes \
    --section LaunchStats \
    --section Occupancy \
    --section SourceCounters \
    --force-overwrite \
    --export "${OUT}/m${m}.stock_leaf" \
    "${PY}" "${HERE}/harness/profile_stock_leaf.py" \
      --m "${m}" \
      --output "${OUT}/m${m}.stock_leaf.launch.json"
done
