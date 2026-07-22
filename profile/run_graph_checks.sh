#!/usr/bin/env bash
set -euo pipefail

# The caller must hold with_all_gpus_lock.sh for this entire script.
ROOT=/home/qinhaiyan/glm52-goal-runs/07-moe_w2_decode_kernel/kernel-harness
SGLANG=/home/qinhaiyan/glm52-goal-runs/07-moe_w2_decode_kernel/sglang
DEEP_GEMM_OVERLAY="$SGLANG/build/deep-gemm-stock-0.1.4.post1"
PYTHON="$ROOT/.venv/bin/python"
TARGET="$ROOT/profile/moe-w2-packed-baseline/harness/graph_replay.py"
ALIGNMENT="${MOE_W2_ALIGNMENT:-128}"
NUM_SMS="${MOE_W2_NUM_SMS:-}"
RUN_NAME="${MOE_W2_RUN_NAME:-moe-w2-packed-baseline}"
RUN_DIR="$ROOT/profile/$RUN_NAME"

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
mkdir -p "$RUN_DIR/cache" "$RUN_DIR/analysis/graph" "$RUN_DIR/reports"

for bucket in m16 m32 m16_current_source_m5 m32_current_source_m9; do
    command=(
        "$PYTHON" "$TARGET"
        --workload "moe_w2_grouped_decode_${bucket}"
        --alignment "$ALIGNMENT"
        --replays 30
        --output "$RUN_DIR/analysis/graph/${bucket}.json"
    )
    if [[ -n "$NUM_SMS" ]]; then
        command+=(--num-sms "$NUM_SMS")
    fi
    "${command[@]}" 2>&1 | tee "$RUN_DIR/reports/graph_${bucket}.log"
done
