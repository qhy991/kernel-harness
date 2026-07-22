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
  # SourceCounters are intentionally collected in a separate lineinfo-enabled
  # report; use that report for source/SASS correlation and stall attribution.
  ncu --import "${run_dir}/reports/${arm}_source.ncu-rep" \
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
  --report "${STOCK}/reports/stock_source.ncu-rep" --tag stock \
  --report "${PSUM}/reports/psum_source.ncu-rep" --tag psum
PYTHONPATH="${NCU_PY}" .venv/bin/python "${COMPARE}/harness/plot_timeline.py" \
  --run-dir "${COMPARE}" \
  --report "${STOCK}/reports/stock_full.ncu-rep" --tag stock \
  --report "${PSUM}/reports/psum_full.ncu-rep" --tag psum

test -s "${PAIR}/reports/paired.nsys-rep"
test -s "${COMPARE}/analysis/compare_stock_vs_psum.txt"
test -s "${COMPARE}/analysis/stall_hotspots_stock.txt"
test -s "${COMPARE}/analysis/stall_hotspots_psum.txt"
rg -q 'Total distinct \(file, line\) entries: [1-9][0-9]*' \
  "${COMPARE}/analysis/stall_hotspots_stock.txt"
rg -q 'Total distinct \(file, line\) entries: [1-9][0-9]*' \
  "${COMPARE}/analysis/stall_hotspots_psum.txt"
for arm in stock psum; do
  run_dir=${STOCK}
  if [[ "${arm}" == psum ]]; then
    run_dir=${PSUM}
  fi
  test -s "${run_dir}/analysis/${arm}_source_cuda_sass.txt"
  # Reject synthetic `?:0`-only attribution: at least one sampled PC must
  # resolve to a real source basename and a positive source line.
  awk '
    $1 ~ /^[0-9]+$/ && $2 ~ /^[0-9]+$/ &&
      $3 != "?" && $4 ~ /^[1-9][0-9]*$/ { found = 1 }
    END { exit(found ? 0 : 1) }
  ' "${COMPARE}/analysis/stall_hotspots_${arm}.txt"
done
test -s "${COMPARE}/analysis/pm_timeline_plots.txt"

# A non-empty timeline file can still contain only "no data" placeholders.
# Require each arm to contain an active base-utilization series and an active
# WarpStates series; low sample counts remain a qualitative report caveat.
require_pm_series() {
  local tag=$1
  local kind=$2
  awk -v wanted="${tag}:" -v kind="${kind}" '
    /^(stock|psum): / {
      in_tag = ($1 == wanted)
      metric = ""
    }
    in_tag && /^pmsampling:/ { metric = $0 }
    in_tag && /\(n=[1-9][0-9]* active samples/ {
      if (kind == "warp" && metric ~ /warps_issue_stalled_/) found = 1
      if (kind == "base" && metric ~ /(throughput|warps_active)/) found = 1
    }
    END { exit(found ? 0 : 1) }
  ' "${COMPARE}/analysis/pm_timeline_plots.txt"
}
for arm in stock psum; do
  require_pm_series "${arm}" base
  require_pm_series "${arm}" warp
done
test -s "${COMPARE}/analysis/cubin_resource_usage.txt"
