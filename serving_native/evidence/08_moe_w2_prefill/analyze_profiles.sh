#!/usr/bin/env bash
set -euo pipefail

# CPU-only report export and ncu_report analysis. Do not place this under the
# GPU lock; it only reads already-collected profiler files.
ROOT=/home/qinhaiyan/glm52-goal-runs/08-moe_w2_prefill/kernel-harness
PAIR=${ROOT}/profile/moe-w2-prefill-paired-nsys-20260722a
STOCK=${ROOT}/profile/moe-w2-prefill-stock-ncu-20260722a
PSUM=${ROOT}/profile/moe-w2-prefill-psum-ncu-20260722a
COMPARE=${ROOT}/profile/moe-w2-prefill-psum-vs-stock-20260722a
HELPERS=/home/qinhaiyan/kernel-design-agents/skills/ncu-report-skill/helpers
NCU_PY=/opt/nvidia/nsight-compute/2026.1.1/extras/python

cd "${ROOT}"
if [[ -e "${COMPARE}" ]]; then
  echo "refusing to reuse profile directory: ${COMPARE}" >&2
  exit 64
fi
mkdir -p "${COMPARE}"/{harness,reports,analysis}

for arm in stock psum; do
  run_dir=${STOCK}
  if [[ "${arm}" == psum ]]; then
    run_dir=${PSUM}
  fi
  ncu --import "${run_dir}/reports/${arm}_full.ncu-rep" \
    --page details --print-details all \
    > "${run_dir}/analysis/${arm}_full_details.txt"
  ncu --import "${run_dir}/reports/${arm}_full.ncu-rep" \
    --page raw --csv \
    > "${run_dir}/analysis/${arm}_full_raw.csv"
  # NCU 2026.1's full set already contains SourceCounters as well as
  # PmSampling; use the same canonical report for source/SASS export.
  ncu --import "${run_dir}/reports/${arm}_full.ncu-rep" \
    --page source --print-source cuda,sass \
    > "${run_dir}/analysis/${arm}_source_cuda_sass.txt"
done

find "${PAIR}/harness/deep_gemm_lineinfo_cache" -type f -name '*.cubin' \
  -print0 | sort -z | while IFS= read -r -d '' cubin; do
    echo "FILE: ${cubin}"
    cuobjdump --dump-resource-usage "${cubin}"
  done > "${COMPARE}/analysis/cubin_resource_usage.txt"

# Preserve the exact helper implementations with the report and execute those
# copies so the analysis is reproducible even if the installed skill evolves.
cp -p --no-clobber \
  "${HELPERS}/analyze_reports.py" \
  "${HELPERS}/extract_stall_hotspots.py" \
  "${HELPERS}/plot_timeline.py" \
  "${HELPERS}/ncu_utils.py" \
  "${COMPARE}/harness/"
sha256sum "${COMPARE}/harness/"*.py \
  > "${COMPARE}/analysis/helper_sha256.txt"

PYTHONPATH="${NCU_PY}" .venv/bin/python "${COMPARE}/harness/analyze_reports.py" \
  --run-dir "${COMPARE}" \
  --report "${STOCK}/reports/stock_full.ncu-rep" --tag stock \
  --report "${PSUM}/reports/psum_full.ncu-rep" --tag psum
PYTHONPATH="${NCU_PY}" .venv/bin/python "${COMPARE}/harness/extract_stall_hotspots.py" \
  --run-dir "${COMPARE}" \
  --report "${STOCK}/reports/stock_full.ncu-rep" --tag stock \
  --report "${PSUM}/reports/psum_full.ncu-rep" --tag psum
PYTHONPATH="${NCU_PY}" .venv/bin/python "${COMPARE}/harness/plot_timeline.py" \
  --run-dir "${COMPARE}" \
  --report "${STOCK}/reports/stock_full.ncu-rep" --tag stock \
  --report "${PSUM}/reports/psum_full.ncu-rep" --tag psum

test -s "${PAIR}/reports/paired.nsys-rep"
test -s "${COMPARE}/analysis/compare_stock_vs_psum.txt"
test -s "${COMPARE}/analysis/stall_hotspots_stock.txt"
test -s "${COMPARE}/analysis/stall_hotspots_psum.txt"
test -s "${COMPARE}/analysis/pm_timeline_plots.txt"
test -s "${COMPARE}/analysis/cubin_resource_usage.txt"
