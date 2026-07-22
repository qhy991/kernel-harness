#!/usr/bin/env bash
set -euo pipefail

# Set MOE_W2_ALIGNMENT to the winning alignment before invoking this script.
# The caller must hold with_all_gpus_lock.sh for the entire script.
ROOT=/home/qinhaiyan/glm52-goal-runs/07-moe_w2_decode_kernel/kernel-harness
SGLANG=/home/qinhaiyan/glm52-goal-runs/07-moe_w2_decode_kernel/sglang
DEEP_GEMM_OVERLAY="$SGLANG/build/deep-gemm-stock-0.1.4.post1"
PYTHON="$ROOT/.venv/bin/python"
BENCH="$ROOT/profile/moe-w2-packed-baseline/harness/benchmark.py"
ALIGNMENT="${MOE_W2_ALIGNMENT:?set MOE_W2_ALIGNMENT to the selected alignment}"
SESSIONS="${MOE_W2_SESSIONS:-3}"
WARMUP="${MOE_W2_WARMUP:-5}"
REPEAT="${MOE_W2_REPEAT:-30}"

export SGLANG_ROOT="$SGLANG"
export DEEP_GEMM_ROOT="$DEEP_GEMM_OVERLAY"
export EXPECTED_DEEP_GEMM_VERSION=0.1.4.post1
export EXPECTED_DEEP_GEMM_EXTENSION_SHA256=cd8beab174071777c972c5948af7706ae2cfb5d2adcdbb7e6fbea253ce3a81bf
export EXPECTED_DEEP_GEMM_DEVICE_SOURCE_SHA256=9c1e70677ede6ba09ab98e629482da7874182f8227907382efe0a81658da5a37
export PYTHONPATH="$DEEP_GEMM_OVERLAY:$SGLANG/python:$ROOT"
export SGLANG_GLM52_OPT=0
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=1024
export DG_JIT_WITH_LINEINFO=1
export DG_JIT_PTXAS_VERBOSE=1
export DG_JIT_DUMP_ASM=1
export DG_PRINT_CONFIGS=1

for num_sms in 116 128 136 140 144 148; do
    run_dir="$ROOT/profile/moe-w2-alignment${ALIGNMENT}-sms${num_sms}"
    mkdir -p "$run_dir/harness" "$run_dir/reports" "$run_dir/analysis/microbench" "$run_dir/cache"
    export SGLANG_DG_CACHE_DIR="$run_dir/cache"
    export DG_JIT_CACHE_DIR="$SGLANG_DG_CACHE_DIR"
    for workload in \
        moe_w2_grouped_decode_m16 \
        moe_w2_grouped_decode_m32 \
        moe_w2_grouped_decode_m16_current_source_m5 \
        moe_w2_grouped_decode_m32_current_source_m9; do
        bucket="${workload#moe_w2_grouped_decode_}"
        "$PYTHON" "$BENCH" \
            --workload "$workload" \
            --alignment "$ALIGNMENT" \
            --num-sms "$num_sms" \
            --sessions "$SESSIONS" \
            --warmup "$WARMUP" \
            --repeat "$REPEAT" \
            --output "$run_dir/analysis/microbench/${bucket}_alignment${ALIGNMENT}_sms${num_sms}.json" \
            2>&1 | tee "$run_dir/reports/${bucket}_alignment${ALIGNMENT}_sms${num_sms}.log"
    done
done
