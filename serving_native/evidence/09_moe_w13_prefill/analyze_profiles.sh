#!/usr/bin/env bash
set -euo pipefail

# CPU-only analysis of immutable profiler reports.
ROOT=/home/qinhaiyan/glm52-goal-runs/09-moe_w13_prefill/kernel-harness
PAIR=${ROOT}/profile/moe-w13-prefill-paired-nsys-20260723b
STOCK=${ROOT}/profile/moe-w13-prefill-stock-ncu-20260723b
PSUM=${ROOT}/profile/moe-w13-prefill-psum-ncu-20260723b
COMPARE=${ROOT}/profile/moe-w13-prefill-psum-vs-stock-20260723b
HELPERS=/home/qinhaiyan/kernel-design-agents/skills/ncu-report-skill/helpers
NCU_PY=/opt/nvidia/nsight-compute/2026.1.1/extras/python

cd "${ROOT}"
if [[ -e "${COMPARE}" || -L "${COMPARE}" ]]; then
  echo "refusing to reuse comparison directory: ${COMPARE}" >&2
  exit 64
fi
mkdir -p "${COMPARE}"/{harness,reports,analysis}

for arm in stock psum; do
  run_dir=${STOCK}
  if [[ "${arm}" == "psum" ]]; then
    run_dir=${PSUM}
  fi
  test -s "${run_dir}/reports/${arm}_full.ncu-rep"
  test -s "${run_dir}/reports/${arm}_source.ncu-rep"
  ncu --import "${run_dir}/reports/${arm}_full.ncu-rep" --page details \
    >"${run_dir}/analysis/${arm}_full_details.txt"
  ncu --import "${run_dir}/reports/${arm}_full.ncu-rep" --page raw --csv \
    >"${run_dir}/analysis/${arm}_full_raw.csv"
  ncu --import "${run_dir}/reports/${arm}_source.ncu-rep" --page source \
    >"${run_dir}/analysis/${arm}_source_cuda_sass.txt"
done

find "${PAIR}/harness/deep_gemm_lineinfo_cache" -type f -name '*.cubin' \
  -print0 | sort -z | while IFS= read -r -d '' cubin; do
    echo "FILE: ${cubin}"
    cuobjdump --dump-resource-usage "${cubin}"
  done >"${COMPARE}/analysis/cubin_resource_usage.txt"

# Archive the exact parser implementations next to their derived data.
cp -p --no-clobber \
  "${HELPERS}/analyze_reports.py" \
  "${HELPERS}/extract_stall_hotspots.py" \
  "${HELPERS}/plot_timeline.py" \
  "${HELPERS}/ncu_utils.py" \
  "${COMPARE}/harness/"
sha256sum "${COMPARE}/harness/"*.py \
  >"${COMPARE}/analysis/helper_sha256.txt"

PYTHONPATH="${NCU_PY}" .venv/bin/python \
  "${COMPARE}/harness/analyze_reports.py" \
  --run-dir "${COMPARE}" \
  --report "${STOCK}/reports/stock_full.ncu-rep" --tag stock \
  --report "${PSUM}/reports/psum_full.ncu-rep" --tag psum
PYTHONPATH="${NCU_PY}" .venv/bin/python \
  "${COMPARE}/harness/extract_stall_hotspots.py" \
  --run-dir "${COMPARE}" \
  --report "${STOCK}/reports/stock_source.ncu-rep" --tag stock \
  --report "${PSUM}/reports/psum_source.ncu-rep" --tag psum
PYTHONPATH="${NCU_PY}" .venv/bin/python \
  "${COMPARE}/harness/plot_timeline.py" \
  --run-dir "${COMPARE}" \
  --report "${STOCK}/reports/stock_full.ncu-rep" --tag stock \
  --report "${PSUM}/reports/psum_full.ncu-rep" --tag psum

test -s "${PAIR}/reports/paired.nsys-rep"
test -s "${COMPARE}/analysis/compare_stock_vs_psum.txt"
test -s "${COMPARE}/analysis/stall_hotspots_stock.txt"
test -s "${COMPARE}/analysis/stall_hotspots_psum.txt"
test -s "${COMPARE}/analysis/pm_timeline_plots.txt"
test -s "${COMPARE}/analysis/cubin_resource_usage.txt"
for arm in stock psum; do
  rg -q 'Total distinct \(file, line\) entries: [1-9][0-9]*' \
    "${COMPARE}/analysis/stall_hotspots_${arm}.txt"
  awk '
    $1 ~ /^[0-9]+$/ && $2 ~ /^[0-9]+$/ &&
      $3 != "?" && $4 ~ /^[1-9][0-9]*$/ { found = 1 }
    END { exit(found ? 0 : 1) }
  ' "${COMPARE}/analysis/stall_hotspots_${arm}.txt"
done

has_pm_warp_series() {
  local tag=$1
  awk -v wanted="${tag}:" '
    /^(stock|psum): / {
      in_tag = ($1 == wanted)
      metric = ""
    }
    in_tag && /^pmsampling:/ { metric = $0 }
    in_tag && /\(n=[1-9][0-9]* active samples/ &&
      metric ~ /warps_issue_stalled_/ { found = 1 }
    END { exit(found ? 0 : 1) }
  ' "${COMPARE}/analysis/pm_timeline_plots.txt"
}
PM_STATUS=${COMPARE}/analysis/pm_series_status.txt
: >"${PM_STATUS}"
for arm in stock psum; do
  has_pm_warp_series "${arm}"
  echo "${arm}.warp_states=available" >>"${PM_STATUS}"
done
