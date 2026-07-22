#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/qinhaiyan/glm52-goal-runs/07-moe_w2_decode_kernel/kernel-harness
RUN_NAME="${MOE_W2_RUN_NAME:-moe-w2-packed-baseline}"
RUN_DIR="$ROOT/profile/$RUN_NAME"
HELPERS=/home/qinhaiyan/kernel-design-agents/skills/ncu-report-skill/helpers
NCU_PYTHON=/opt/nvidia/nsight-compute/2026.1.1/extras/python

if [[ ! -f "$NCU_PYTHON/ncu_report.py" ]]; then
    echo "Nsight Compute Python bindings missing: $NCU_PYTHON/ncu_report.py" >&2
    exit 1
fi
export PYTHONPATH="$NCU_PYTHON${PYTHONPATH:+:$PYTHONPATH}"

python3 "$HELPERS/analyze_reports.py" \
    --run-dir "$RUN_DIR" \
    --report "$RUN_DIR/reports/full_m16.ncu-rep" --tag m16 \
    --report "$RUN_DIR/reports/full_m32.ncu-rep" --tag m32 \
    --report "$RUN_DIR/reports/full_m16_current_source_m5.ncu-rep" --tag m16_source_m5 \
    --report "$RUN_DIR/reports/full_m32_current_source_m9.ncu-rep" --tag m32_source_m9

python3 "$HELPERS/extract_stall_hotspots.py" \
    --run-dir "$RUN_DIR" \
    --report "$RUN_DIR/reports/source_m16.ncu-rep" --tag m16 \
    --report "$RUN_DIR/reports/source_m32.ncu-rep" --tag m32 \
    --report "$RUN_DIR/reports/source_m16_current_source_m5.ncu-rep" --tag m16_source_m5 \
    --report "$RUN_DIR/reports/source_m32_current_source_m9.ncu-rep" --tag m32_source_m9

python3 "$HELPERS/plot_timeline.py" \
    --run-dir "$RUN_DIR" \
    --report "$RUN_DIR/reports/full_m16.ncu-rep" --tag m16 \
    --report "$RUN_DIR/reports/full_m32.ncu-rep" --tag m32 \
    --report "$RUN_DIR/reports/full_m16_current_source_m5.ncu-rep" --tag m16_source_m5 \
    --report "$RUN_DIR/reports/full_m32_current_source_m9.ncu-rep" --tag m32_source_m9

for bucket in m16 m32 m16_current_source_m5 m32_current_source_m9; do
    ncu --import "$RUN_DIR/reports/full_${bucket}.ncu-rep" --page details \
        > "$RUN_DIR/analysis/details_${bucket}.txt"
    ncu --import "$RUN_DIR/reports/full_${bucket}.ncu-rep" --page raw --csv \
        > "$RUN_DIR/analysis/raw_${bucket}.csv"
    ncu --import "$RUN_DIR/reports/source_${bucket}.ncu-rep" --page source \
        > "$RUN_DIR/analysis/source_${bucket}.txt"
done

find "$RUN_DIR/cache" -type f -print | LC_ALL=C sort \
    > "$RUN_DIR/analysis/jit_cache_files.txt"
while IFS= read -r artifact; do
    sha256sum "$artifact"
done < "$RUN_DIR/analysis/jit_cache_files.txt" \
    > "$RUN_DIR/analysis/jit_cache_sha256.txt"
