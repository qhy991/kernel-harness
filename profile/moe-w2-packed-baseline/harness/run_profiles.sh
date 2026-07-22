#!/usr/bin/env bash
set -euo pipefail

# The caller must hold with_all_gpus_lock.sh for this entire script.
ROOT=/home/qinhaiyan/glm52-goal-runs/07-moe_w2_decode_kernel/kernel-harness
SGLANG=/home/qinhaiyan/glm52-goal-runs/07-moe_w2_decode_kernel/sglang
DEEP_GEMM_OVERLAY="$SGLANG/build/deep-gemm-stock-0.1.4.post1"
RUN_NAME="${MOE_W2_RUN_NAME:-moe-w2-packed-baseline}"
ALIGNMENT="${MOE_W2_ALIGNMENT:-128}"
NUM_SMS="${MOE_W2_NUM_SMS:-}"
RUN_DIR="$ROOT/profile/$RUN_NAME"
PYTHON="$ROOT/.venv/bin/python"
TARGET="$RUN_DIR/harness/profile_once.py"
KERNEL_REGEX='regex:sm100_fp8_fp4_gemm_1d1d'

export SGLANG_ROOT="$SGLANG"
export DEEP_GEMM_ROOT="$DEEP_GEMM_OVERLAY"
export EXPECTED_DEEP_GEMM_VERSION=0.1.4.post1
export EXPECTED_DEEP_GEMM_EXTENSION_SHA256=cd8beab174071777c972c5948af7706ae2cfb5d2adcdbb7e6fbea253ce3a81bf
export EXPECTED_DEEP_GEMM_DEVICE_SOURCE_SHA256=9c1e70677ede6ba09ab98e629482da7874182f8227907382efe0a81658da5a37
export PYTHONPATH="$DEEP_GEMM_OVERLAY:$SGLANG/python:$ROOT"
export SGLANG_GLM52_OPT=0
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=1024
export SGLANG_DG_CACHE_DIR="$RUN_DIR/cache"
export DG_JIT_CACHE_DIR="$SGLANG_DG_CACHE_DIR"
export DG_JIT_WITH_LINEINFO=1
export DG_JIT_PTXAS_VERBOSE=1
export DG_JIT_DUMP_ASM=1
export DG_PRINT_CONFIGS=1
export DG_USE_NVIDIA_TOOLS=1
mkdir -p "$RUN_DIR/cache" "$RUN_DIR/reports" "$RUN_DIR/analysis"

for bucket in m16 m32 m16_current_source_m5 m32_current_source_m9; do
    workload="moe_w2_grouped_decode_${bucket}"
    target_args=(
        --workload "$workload"
        --alignment "$ALIGNMENT"
    )
    if [[ -n "$NUM_SMS" ]]; then
        target_args+=(--num-sms "$NUM_SMS")
    fi

    nsys profile \
        --force-overwrite=true \
        --trace=cuda,nvtx,osrt \
        --capture-range=cudaProfilerApi \
        --capture-range-end=stop \
        --output="$RUN_DIR/reports/nsys_${bucket}" \
        "$PYTHON" "$TARGET" \
        "${target_args[@]}" \
        --metadata "$RUN_DIR/analysis/profile_metadata_${bucket}.json" \
        2>&1 | tee "$RUN_DIR/reports/nsys_${bucket}.log"

    ncu \
        --force-overwrite \
        --profile-from-start off \
        --set full \
        --section PmSampling \
        --section PmSampling_WarpStates \
        --kernel-name "$KERNEL_REGEX" \
        --launch-count 1 \
        --export "$RUN_DIR/reports/full_${bucket}" \
        "$PYTHON" "$TARGET" \
        "${target_args[@]}" \
        --metadata "$RUN_DIR/analysis/ncu_full_metadata_${bucket}.json" \
        2>&1 | tee "$RUN_DIR/reports/full_${bucket}.log"

    ncu \
        --force-overwrite \
        --profile-from-start off \
        --section SourceCounters \
        --kernel-name "$KERNEL_REGEX" \
        --launch-count 1 \
        --export "$RUN_DIR/reports/source_${bucket}" \
        "$PYTHON" "$TARGET" \
        "${target_args[@]}" \
        --metadata "$RUN_DIR/analysis/ncu_source_metadata_${bucket}.json" \
        2>&1 | tee "$RUN_DIR/reports/source_${bucket}.log"
done
