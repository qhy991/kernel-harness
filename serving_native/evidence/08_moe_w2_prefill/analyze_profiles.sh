#!/usr/bin/env bash
set -euo pipefail

# CPU-only report export and ncu_report analysis. Do not place this under the
# GPU lock; it only reads already-collected profiler files.
ROOT=/home/qinhaiyan/glm52-goal-runs/08-moe_w2_prefill/kernel-harness
PAIR=${ROOT}/profile/moe-w2-prefill-paired-nsys-20260722a
STOCK=${ROOT}/profile/moe-w2-prefill-stock-ncu-20260722a
PSUM=${ROOT}/profile/moe-w2-prefill-psum-ncu-20260722a
# The `20260722a` CPU analysis is preserved as a failed strict-base-series
# attempt: NCU 2026.1.1 exposes real WarpStates instances but returns no
# per-instance values for the four optional base-utilization metric names.
COMPARE=${ROOT}/profile/moe-w2-prefill-psum-vs-stock-20260722b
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
  # These canonical imports were produced successfully by the preserved
  # `20260722a` analysis before its later PM-base assertion failed. Reuse them
  # byte-for-byte instead of overwriting immutable evidence during this retry.
  test -s "${run_dir}/analysis/${arm}_full_details.txt"
  test -s "${run_dir}/analysis/${arm}_full_raw.csv"
  test -s "${run_dir}/analysis/${arm}_source_cuda_sass.txt"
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
# Require a real WarpStates series for each arm. Record whether optional base
# utilization series are available; aggregate utilization remains in the full
# NCU metrics when this NCU build exposes no per-instance base series.
has_pm_series() {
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
PM_STATUS=${COMPARE}/analysis/pm_series_status.txt
: > "${PM_STATUS}"
for arm in stock psum; do
  if ! has_pm_series "${arm}" warp; then
    echo "${arm}: no active WarpStates PM series" >&2
    exit 1
  fi
  echo "${arm}.warp_states=available" >> "${PM_STATUS}"
  if has_pm_series "${arm}" base; then
    echo "${arm}.base_utilization=available" >> "${PM_STATUS}"
  else
    echo "${arm}.base_utilization=unavailable_in_ncu_python_instances" \
      >> "${PM_STATUS}"
  fi
done
test -s "${PM_STATUS}"
test -s "${COMPARE}/analysis/cubin_resource_usage.txt"
