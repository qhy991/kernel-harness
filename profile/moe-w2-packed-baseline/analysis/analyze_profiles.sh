#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/qinhaiyan/glm52-goal-runs/07-moe_w2_decode_kernel/kernel-harness
ALIGNMENT="${MOE_W2_ALIGNMENT:?set MOE_W2_ALIGNMENT to the profiled alignment}"
ATTEMPT="${MOE_W2_PROFILE_ATTEMPT:?set MOE_W2_PROFILE_ATTEMPT from run_profiles.sh}"
case "$ALIGNMENT" in
    16|32|64|96|128) ;;
    *) echo "invalid MOE_W2_ALIGNMENT=$ALIGNMENT" >&2; exit 64 ;;
esac
if [[ ! "$ATTEMPT" =~ ^profile_[A-Za-z0-9_.-]+$ ]]; then
    echo "MOE_W2_PROFILE_ATTEMPT is not a generated profile attempt name" >&2
    exit 64
fi
if [[ "$ALIGNMENT" == 128 ]]; then
    RUN_NAME=moe-w2-packed-baseline
else
    RUN_NAME="moe-w2-alignment${ALIGNMENT}"
fi
RUN_DIR="$ROOT/profile/$RUN_NAME"
REPORT_DIR="$RUN_DIR/reports/$ATTEMPT"
ATTEMPT_DIR="$RUN_DIR/analysis/profiles/$ATTEMPT"
DERIVED_DIR="$ATTEMPT_DIR/analysis"
NSYS_DERIVED_DIR="$DERIVED_DIR/nsys"
HELPERS=/home/qinhaiyan/kernel-design-agents/skills/ncu-report-skill/helpers
NCU_PYTHON=/opt/nvidia/nsight-compute/2026.1.1/extras/python

if [[ ! -f "$NCU_PYTHON/ncu_report.py" ]]; then
    echo "Nsight Compute Python bindings missing: $NCU_PYTHON/ncu_report.py" >&2
    exit 1
fi
export PYTHONPATH="$NCU_PYTHON${PYTHONPATH:+:$PYTHONPATH}"

for bucket in m16 m32 m16_current_source_m5 m32_current_source_m9; do
    for report in \
        "$REPORT_DIR/nsys_${bucket}.nsys-rep" \
        "$REPORT_DIR/full_${bucket}.ncu-rep" \
        "$REPORT_DIR/source_${bucket}.ncu-rep"; do
        if [[ ! -s "$report" ]]; then
            echo "profile report missing or empty: $report" >&2
            exit 65
        fi
    done
done

python3 "$HELPERS/analyze_reports.py" \
    --run-dir "$ATTEMPT_DIR" \
    --report "$REPORT_DIR/full_m16.ncu-rep" --tag m16 \
    --report "$REPORT_DIR/full_m32.ncu-rep" --tag m32 \
    --report "$REPORT_DIR/full_m16_current_source_m5.ncu-rep" --tag m16_source_m5 \
    --report "$REPORT_DIR/full_m32_current_source_m9.ncu-rep" --tag m32_source_m9

python3 "$HELPERS/extract_stall_hotspots.py" \
    --run-dir "$ATTEMPT_DIR" \
    --report "$REPORT_DIR/source_m16.ncu-rep" --tag m16 \
    --report "$REPORT_DIR/source_m32.ncu-rep" --tag m32 \
    --report "$REPORT_DIR/source_m16_current_source_m5.ncu-rep" --tag m16_source_m5 \
    --report "$REPORT_DIR/source_m32_current_source_m9.ncu-rep" --tag m32_source_m9

python3 "$HELPERS/plot_timeline.py" \
    --run-dir "$ATTEMPT_DIR" \
    --report "$REPORT_DIR/full_m16.ncu-rep" --tag m16 \
    --report "$REPORT_DIR/full_m32.ncu-rep" --tag m32 \
    --report "$REPORT_DIR/full_m16_current_source_m5.ncu-rep" --tag m16_source_m5 \
    --report "$REPORT_DIR/full_m32_current_source_m9.ncu-rep" --tag m32_source_m9

mkdir -p "$DERIVED_DIR" "$NSYS_DERIVED_DIR"
for bucket in m16 m32 m16_current_source_m5 m32_current_source_m9; do
    sqlite="$ATTEMPT_DIR/nsys_${bucket}.sqlite"
    if [[ ! -s "$sqlite" ]]; then
        echo "Nsys SQLite export missing or empty: $sqlite" >&2
        exit 65
    fi
    nsys stats --quiet --timeunit nsec \
        --report cuda_api_trace --format csv --output - "$sqlite" \
        > "$NSYS_DERIVED_DIR/nsys_cuda_api_trace_${bucket}.csv"
    nsys stats --quiet --timeunit nsec \
        --report cuda_gpu_trace:base --format csv --output - "$sqlite" \
        > "$NSYS_DERIVED_DIR/nsys_cuda_gpu_trace_${bucket}.csv"
    nsys stats --quiet --timeunit nsec \
        --report cuda_kern_exec_trace:base --format csv --output - "$sqlite" \
        > "$NSYS_DERIVED_DIR/nsys_cuda_kern_exec_trace_${bucket}.csv"
    for trace in \
        "$NSYS_DERIVED_DIR/nsys_cuda_api_trace_${bucket}.csv" \
        "$NSYS_DERIVED_DIR/nsys_cuda_gpu_trace_${bucket}.csv" \
        "$NSYS_DERIVED_DIR/nsys_cuda_kern_exec_trace_${bucket}.csv"; do
        if [[ ! -s "$trace" ]]; then
            echo "offline Nsys trace export missing or empty: $trace" >&2
            exit 65
        fi
    done

    ncu --import "$REPORT_DIR/full_${bucket}.ncu-rep" --page details \
        > "$DERIVED_DIR/details_${bucket}.txt"
    ncu --import "$REPORT_DIR/full_${bucket}.ncu-rep" --page raw --csv \
        > "$DERIVED_DIR/raw_${bucket}.csv"
    ncu --import "$REPORT_DIR/source_${bucket}.ncu-rep" --page source \
        > "$DERIVED_DIR/source_${bucket}.txt"
done

find "$RUN_DIR/cache" -type f -print | LC_ALL=C sort \
    > "$DERIVED_DIR/jit_cache_files.txt"
while IFS= read -r artifact; do
    sha256sum "$artifact"
done < "$DERIVED_DIR/jit_cache_files.txt" \
    > "$DERIVED_DIR/jit_cache_sha256.txt"
