#!/usr/bin/env bash
set -euo pipefail

# Profile only an alignment already captured by the canonical paired campaign.
# The caller must hold with_all_gpus_lock.sh for this entire script.
ROOT=/home/qinhaiyan/glm52-goal-runs/07-moe_w2_decode_kernel/kernel-harness
SGLANG=/home/qinhaiyan/glm52-goal-runs/07-moe_w2_decode_kernel/sglang
DEEP_GEMM_OVERLAY="$SGLANG/build/deep-gemm-stock-0.1.4.post1"
PYTHON="$ROOT/.venv/bin/python"
TARGET="$ROOT/profile/moe-w2-packed-baseline/harness/profile_once.py"
EVIDENCE="$ROOT/evidence/glm52_prod_07_moe_w2_decode_kernel"
SUMMARIZER="$EVIDENCE/summarize_paired.py"
INVENTORY="$EVIDENCE/inventory_jit_cache.py"
MANIFEST="$EVIDENCE/alignment_campaign_manifest.json"
ALIGNMENT="${MOE_W2_ALIGNMENT:?set MOE_W2_ALIGNMENT to the selected alignment}"
KERNEL_REGEX='regex:sm100_fp8_fp4_gemm_1d1d'

if [[ "${CUDA_VISIBLE_DEVICES:-}" != "0,1,2,3" ]]; then
    echo "run_profiles.sh requires with_all_gpus_lock.sh" >&2
    exit 64
fi
case "$ALIGNMENT" in
    16|32|64|96|128) ;;
    *) echo "invalid MOE_W2_ALIGNMENT=$ALIGNMENT" >&2; exit 64 ;;
esac
if [[ -n "${MOE_W2_NUM_SMS:-}" ]]; then
    echo "SM-reservation profiling is disabled until an SMS campaign is selected" >&2
    exit 66
fi
if [[ "$ALIGNMENT" == 128 ]]; then
    RUN_NAME=moe-w2-packed-baseline
else
    RUN_NAME="moe-w2-alignment${ALIGNMENT}"
fi
RUN_DIR="$ROOT/profile/$RUN_NAME"

export SGLANG_ROOT="$SGLANG"
export DEEP_GEMM_ROOT="$DEEP_GEMM_OVERLAY"
export EXPECTED_DEEP_GEMM_VERSION=0.1.4.post1
export EXPECTED_DEEP_GEMM_EXTENSION_SHA256=cd8beab174071777c972c5948af7706ae2cfb5d2adcdbb7e6fbea253ce3a81bf
export EXPECTED_DEEP_GEMM_DEVICE_SOURCE_SHA256=9c1e70677ede6ba09ab98e629482da7874182f8227907382efe0a81658da5a37
export PYTHONPATH="$DEEP_GEMM_OVERLAY:$SGLANG/python:$ROOT"
export SGLANG_GLM52_OPT=0
export SGLANG_DEEPGEMM_PDL=true
export SGLANG_JIT_DEEPGEMM_PRECOMPILE=0
export SGLANG_JIT_DEEPGEMM_FAST_WARMUP=0
export SGL_DG_USE_NVRTC=0
export DG_JIT_USE_NVRTC=0
export SGLANG_DEEPGEMM_SANITY_CHECK=0
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=1024
export SGLANG_DG_CACHE_DIR="$RUN_DIR/cache"
export DG_JIT_CACHE_DIR="$SGLANG_DG_CACHE_DIR"
export DG_JIT_WITH_LINEINFO=1
export DG_JIT_PTXAS_VERBOSE=1
export DG_JIT_DUMP_ASM=1
export DG_PRINT_CONFIGS=1
export DG_USE_NVIDIA_TOOLS=1

campaign_id=$("$PYTHON" "$SUMMARIZER" \
    --manifest "$MANIFEST" --print-campaign-id --require-measurement-head)
"$PYTHON" "$INVENTORY" \
    --expected-alignment "$ALIGNMENT" \
    --campaign-id "$campaign_id" \
    --require-asm \
    "$RUN_DIR"

attempt="profile_${campaign_id}_$(date -u +%Y%m%dT%H%M%SZ)_$$_${RANDOM}"
report_dir="$RUN_DIR/reports/$attempt"
analysis_dir="$RUN_DIR/analysis/profiles/$attempt"
mkdir -p "$RUN_DIR/reports" "$RUN_DIR/analysis/profiles"
mkdir "$report_dir" "$analysis_dir"

validate_config() {
    local metadata="$1"
    local workload="$2"
    "$PYTHON" "$SUMMARIZER" \
        --manifest "$MANIFEST" \
        --validate-config-metadata "$metadata" \
        --expected-workload "$workload" \
        --expected-alignment "$ALIGNMENT"
}

require_profiled_kernel() {
    local report="$1"
    local kind="$2"
    local extract="$3"
    if [[ ! -s "$report" ]]; then
        echo "$kind report missing or empty: $report" >&2
        exit 65
    fi
    if ! grep -Fq 'sm100_fp8_fp4_gemm_1d1d' "$extract"; then
        echo "$kind report did not capture the selected W2 kernel: $report" >&2
        exit 65
    fi
}

for bucket in m16 m32 m16_current_source_m5 m32_current_source_m9; do
    workload="moe_w2_grouped_decode_${bucket}"
    target_args=(
        --workload "$workload"
        --alignment "$ALIGNMENT"
        --warmup 3
        --campaign-id "$campaign_id"
    )

    nsys_log="$report_dir/nsys_${bucket}.log"
    nsys_metadata="$analysis_dir/nsys_metadata_${bucket}.json"
    nsys profile \
        --trace=cuda,nvtx,osrt \
        --capture-range=cudaProfilerApi \
        --capture-range-end=stop \
        --output="$report_dir/nsys_${bucket}" \
        "$PYTHON" "$TARGET" \
        "${target_args[@]}" \
        --config-log-path "$nsys_log" \
        --metadata "$nsys_metadata" \
        2>&1 | tee "$nsys_log"
    validate_config "$nsys_metadata" "$workload"
    nsys_report="$report_dir/nsys_${bucket}.nsys-rep"
    nsys_extract="$analysis_dir/nsys_cuda_gpu_kern_sum_${bucket}.csv"
    nsys stats \
        --force-export=true \
        --sqlite "$analysis_dir/nsys_${bucket}.sqlite" \
        --report cuda_gpu_kern_sum \
        --format csv \
        --output - \
        "$nsys_report" > "$nsys_extract"
    require_profiled_kernel "$nsys_report" "Nsight Systems" "$nsys_extract"

    full_log="$report_dir/full_${bucket}.log"
    full_metadata="$analysis_dir/ncu_full_metadata_${bucket}.json"
    ncu \
        --profile-from-start off \
        --set full \
        --section PmSampling \
        --section PmSampling_WarpStates \
        --kernel-name "$KERNEL_REGEX" \
        --launch-count 1 \
        --export "$report_dir/full_${bucket}" \
        "$PYTHON" "$TARGET" \
        "${target_args[@]}" \
        --config-log-path "$full_log" \
        --metadata "$full_metadata" \
        2>&1 | tee "$full_log"
    validate_config "$full_metadata" "$workload"
    full_report="$report_dir/full_${bucket}.ncu-rep"
    full_extract="$analysis_dir/ncu_full_details_${bucket}.csv"
    ncu --import "$full_report" --page details --csv > "$full_extract"
    require_profiled_kernel "$full_report" "Nsight Compute full" "$full_extract"

    source_log="$report_dir/source_${bucket}.log"
    source_metadata="$analysis_dir/ncu_source_metadata_${bucket}.json"
    ncu \
        --profile-from-start off \
        --section SourceCounters \
        --kernel-name "$KERNEL_REGEX" \
        --launch-count 1 \
        --export "$report_dir/source_${bucket}" \
        "$PYTHON" "$TARGET" \
        "${target_args[@]}" \
        --config-log-path "$source_log" \
        --metadata "$source_metadata" \
        2>&1 | tee "$source_log"
    validate_config "$source_metadata" "$workload"
    source_report="$report_dir/source_${bucket}.ncu-rep"
    source_extract="$analysis_dir/ncu_source_details_${bucket}.csv"
    ncu --import "$source_report" --page details --csv > "$source_extract"
    require_profiled_kernel "$source_report" "Nsight Compute source" "$source_extract"
done

echo "profile attempt: $attempt"
echo "reports: $report_dir"
echo "metadata: $analysis_dir"
