#!/usr/bin/env bash
set -euo pipefail

# The caller must hold with_all_gpus_lock.sh for this entire script.
ROOT=/home/qinhaiyan/glm52-goal-runs/07-moe_w2_decode_kernel/kernel-harness
SGLANG=/home/qinhaiyan/glm52-goal-runs/07-moe_w2_decode_kernel/sglang
PYTHON="$ROOT/.venv/bin/python"
TARGET="$ROOT/profile/moe-w2-packed-baseline/harness/graph_replay.py"
ALIGNMENT="${MOE_W2_ALIGNMENT:-128}"
NUM_SMS="${MOE_W2_NUM_SMS:-}"
RUN_NAME="${MOE_W2_RUN_NAME:-moe-w2-packed-baseline}"
RUN_DIR="$ROOT/profile/$RUN_NAME"

export SGLANG_ROOT="$SGLANG"
export PYTHONPATH="$SGLANG/python:$ROOT"
export SGLANG_GLM52_OPT=0
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=1024
export SGLANG_DG_CACHE_DIR="$RUN_DIR/cache"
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
