#!/usr/bin/env bash
set -euo pipefail

# The caller must hold with_all_gpus_lock.sh for this entire script.
ROOT=/home/qinhaiyan/glm52-goal-runs/07-moe_w2_decode_kernel/kernel-harness
SGLANG=/home/qinhaiyan/glm52-goal-runs/07-moe_w2_decode_kernel/sglang
DEEP_GEMM_OVERLAY="$SGLANG/build/deep-gemm-stock-0.1.4.post1"
PYTHON="$ROOT/.venv/bin/python"
BENCH="$ROOT/profile/moe-w2-packed-baseline/harness/benchmark.py"
PROFILE_ONCE="$ROOT/profile/moe-w2-packed-baseline/harness/profile_once.py"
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

mkdir -p "$ROOT/profile/moe-w2-packed-baseline/cache"
export SGLANG_DG_CACHE_DIR="$ROOT/profile/moe-w2-packed-baseline/cache"
export DG_JIT_CACHE_DIR="$SGLANG_DG_CACHE_DIR"
"$PYTHON" \
    "$ROOT/evidence/glm52_prod_07_moe_w2_decode_kernel/collect_environment.py" \
    2>&1 | tee "$ROOT/evidence/glm52_prod_07_moe_w2_decode_kernel/environment.log"

run_one() {
    local alignment="$1"
    local workload="$2"
    local bucket="${workload#moe_w2_grouped_decode_}"
    local run_name
    if [[ "$alignment" == "128" ]]; then
        run_name=moe-w2-packed-baseline
    else
        run_name="moe-w2-alignment${alignment}"
    fi
    local run_dir="$ROOT/profile/$run_name"
    mkdir -p "$run_dir/harness" "$run_dir/reports" "$run_dir/analysis/microbench" "$run_dir/cache"
    export SGLANG_DG_CACHE_DIR="$run_dir/cache"
    export DG_JIT_CACHE_DIR="$SGLANG_DG_CACHE_DIR"
    # get_best_config recomputes the alignment-specific config, but its
    # DG_PRINT_CONFIGS diagnostic is emitted only once per GEMM descriptor in a
    # process. Launch candidate-first in a fresh process so the log proves the
    # candidate BM instead of showing only the stock reference BM.
    "$PYTHON" "$PROFILE_ONCE" \
        --workload "$workload" \
        --alignment "$alignment" \
        --warmup 0 \
        --metadata "$run_dir/analysis/config_${bucket}_alignment${alignment}.json" \
        2>&1 | tee "$run_dir/reports/config_${bucket}_alignment${alignment}.log"
    "$PYTHON" "$BENCH" \
        --workload "$workload" \
        --alignment "$alignment" \
        --sessions "$SESSIONS" \
        --warmup "$WARMUP" \
        --repeat "$REPEAT" \
        --output "$run_dir/analysis/microbench/${bucket}_alignment${alignment}.json" \
        2>&1 | tee "$run_dir/reports/${bucket}_alignment${alignment}.log"
}

for alignment in 128 32 64 96; do
    run_one "$alignment" moe_w2_grouped_decode_m16
    run_one "$alignment" moe_w2_grouped_decode_m32
    run_one "$alignment" moe_w2_grouped_decode_m16_current_source_m5
    run_one "$alignment" moe_w2_grouped_decode_m32_current_source_m9
done
