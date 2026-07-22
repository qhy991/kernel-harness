#!/usr/bin/env bash
set -euo pipefail

# The complete campaign is one serialized GPU command. Invoke only through:
#   /home/qinhaiyan/glm52-goal-runs/with_all_gpus_lock.sh \
#     evidence/glm52_prod_07_moe_w2_decode_kernel/run_alignment_campaign.sh

ROOT=/home/qinhaiyan/glm52-goal-runs/07-moe_w2_decode_kernel/kernel-harness
SGLANG=/home/qinhaiyan/glm52-goal-runs/07-moe_w2_decode_kernel/sglang
DEEP_GEMM_OVERLAY="$SGLANG/build/deep-gemm-stock-0.1.4.post1"
PYTHON="$ROOT/.venv/bin/python"
HARNESS="$ROOT/profile/moe-w2-packed-baseline/harness"
EVIDENCE="$ROOT/evidence/glm52_prod_07_moe_w2_decode_kernel"

if [[ "${CUDA_VISIBLE_DEVICES:-}" != "0,1,2,3" ]]; then
    echo "run_alignment_campaign.sh requires the all-GPU lock wrapper" >&2
    exit 64
fi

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
export DG_USE_NVIDIA_TOOLS=1

workloads=(
    moe_w2_grouped_decode_m16
    moe_w2_grouped_decode_m32
    moe_w2_grouped_decode_m16_current_source_m5
    moe_w2_grouped_decode_m32_current_source_m9
)
alignments=(128 32 64 96)

"$PYTHON" "$EVIDENCE/collect_environment.py" 2>&1 | tee "$EVIDENCE/environment.log"

for alignment in "${alignments[@]}"; do
    if [[ "$alignment" == 128 ]]; then
        run_name=moe-w2-packed-baseline
    else
        run_name="moe-w2-alignment${alignment}"
    fi
    run_dir="$ROOT/profile/$run_name"
    mkdir -p "$run_dir/analysis" "$run_dir/cache" "$run_dir/harness" "$run_dir/reports"
    export SGLANG_DG_CACHE_DIR="$run_dir/cache"
    export DG_JIT_CACHE_DIR="$SGLANG_DG_CACHE_DIR"

    for workload in "${workloads[@]}"; do
        # Fresh process + empty-per-campaign cache means the requested candidate
        # alignment is the first configuration selected and printed for this
        # workload. This is config/JIT identity capture, not timing evidence.
        "$PYTHON" "$HARNESS/profile_once.py" \
            --workload "$workload" \
            --alignment "$alignment" \
            --warmup 0 \
            --metadata "$run_dir/analysis/config_${workload}.json" \
            2>&1 | tee "$run_dir/reports/config_${workload}.log"

        "$PYTHON" "$HARNESS/benchmark.py" \
            --workload "$workload" \
            --alignment "$alignment" \
            --warmup 5 \
            --repeat 30 \
            --sessions 3 \
            --output "$run_dir/reports/paired_${workload}.json" \
            2>&1 | tee "$run_dir/reports/paired_${workload}.log"
    done
done
