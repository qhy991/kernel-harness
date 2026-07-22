#!/usr/bin/env bash
set -euo pipefail

# One invocation owns the complete serialized portfolio. Invoke only through
# /home/qinhaiyan/glm52-goal-runs/with_all_gpus_lock.sh.
ROOT=/home/qinhaiyan/glm52-goal-runs/07-moe_w2_decode_kernel/kernel-harness
SGLANG=/home/qinhaiyan/glm52-goal-runs/07-moe_w2_decode_kernel/sglang
DEEP_GEMM_OVERLAY="$SGLANG/build/deep-gemm-stock-0.1.4.post1"
PYTHON="$ROOT/.venv/bin/python"
BENCH="$ROOT/profile/moe-w2-packed-baseline/harness/benchmark.py"
PROFILE_ONCE="$ROOT/profile/moe-w2-packed-baseline/harness/profile_once.py"
EVIDENCE="$ROOT/evidence/glm52_prod_07_moe_w2_decode_kernel"
SUMMARIZER="$EVIDENCE/summarize_paired.py"
INVENTORY="$EVIDENCE/inventory_jit_cache.py"
MANIFEST="$EVIDENCE/alignment_campaign_manifest.json"
SESSIONS=3
WARMUP=5
REPEAT=30

if [[ "${CUDA_VISIBLE_DEVICES:-}" != "0,1,2,3" ]]; then
    echo "run_alignment_portfolio.sh requires with_all_gpus_lock.sh" >&2
    exit 64
fi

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
# Run established legal tiles before the boundary BM16 experiment so a BM16
# compile rejection still leaves the stock/intermediate portfolio preserved.
alignments=(128 32 64 96 16)

# A new manifest may only adopt an empty authoritative artifact set. Existing
# complete rows are resumable under their manifest; unrelated stale caches or
# rows are never silently mixed into a new campaign.
if [[ ! -e "$MANIFEST" ]]; then
    for alignment in "${alignments[@]}"; do
        if [[ "$alignment" == 128 ]]; then
            run_name=moe-w2-packed-baseline
        else
            run_name="moe-w2-alignment${alignment}"
        fi
        run_dir="$ROOT/profile/$run_name"
        if [[ -d "$run_dir/cache" ]] && find "$run_dir/cache" -type f -print -quit | grep -q .; then
            echo "refusing to adopt pre-manifest JIT cache: $run_dir/cache" >&2
            exit 65
        fi
        if compgen -G "$run_dir/analysis/microbench/*.json" >/dev/null || \
           compgen -G "$run_dir/analysis/config_*.json" >/dev/null; then
            echo "refusing to adopt pre-manifest measurement artifacts: $run_dir" >&2
            exit 65
        fi
    done
fi

campaign_id=$("$PYTHON" "$SUMMARIZER" \
    --manifest "$MANIFEST" --init-manifest --require-measurement-head)
if [[ -z "$campaign_id" ]]; then
    echo "failed to initialize campaign identity" >&2
    exit 65
fi

environment_log="$EVIDENCE/environment_${campaign_id}.log"
if [[ ! -e "$environment_log" ]]; then
    environment_log_tmp="${environment_log}.tmp.$$"
    rm -f "$environment_log_tmp"
    "$PYTHON" "$EVIDENCE/collect_environment.py" 2>&1 | tee "$environment_log_tmp"
    mv "$environment_log_tmp" "$environment_log"
fi

validate_config() {
    local metadata="$1"
    local workload="$2"
    local alignment="$3"
    "$PYTHON" "$SUMMARIZER" \
        --manifest "$MANIFEST" \
        --validate-config-metadata "$metadata" \
        --expected-workload "$workload" \
        --expected-alignment "$alignment"
}

validate_result() {
    local result="$1"
    local workload="$2"
    local alignment="$3"
    "$PYTHON" "$SUMMARIZER" \
        --manifest "$MANIFEST" \
        --validate-artifact "$result" \
        --expected-workload "$workload" \
        --expected-alignment "$alignment"
}

for alignment in "${alignments[@]}"; do
    if [[ "$alignment" == 128 ]]; then
        run_name=moe-w2-packed-baseline
    else
        run_name="moe-w2-alignment${alignment}"
    fi
    run_dir="$ROOT/profile/$run_name"
    mkdir -p "$run_dir/analysis/microbench" "$run_dir/cache" "$run_dir/harness" "$run_dir/reports"
    export SGLANG_DG_CACHE_DIR="$run_dir/cache"
    export DG_JIT_CACHE_DIR="$SGLANG_DG_CACHE_DIR"

    for workload in "${workloads[@]}"; do
        bucket="${workload#moe_w2_grouped_decode_}"
        metadata="$run_dir/analysis/config_${bucket}_alignment${alignment}.json"
        if [[ -e "$metadata" ]]; then
            validate_config "$metadata" "$workload" "$alignment"
        else
            attempt="$(date -u +%Y%m%dT%H%M%SZ)-$$-${RANDOM}"
            config_log="$run_dir/reports/config_${bucket}_alignment${alignment}.${campaign_id}.${attempt}.log"
            "$PYTHON" "$PROFILE_ONCE" \
                --workload "$workload" \
                --alignment "$alignment" \
                --warmup 0 \
                --campaign-id "$campaign_id" \
                --config-log-path "$config_log" \
                --metadata "$metadata" \
                2>&1 | tee "$config_log"
            validate_config "$metadata" "$workload" "$alignment"
        fi

        result="$run_dir/analysis/microbench/${bucket}_alignment${alignment}.json"
        if [[ -e "$result" ]]; then
            validate_result "$result" "$workload" "$alignment"
        else
            attempt="$(date -u +%Y%m%dT%H%M%SZ)-$$-${RANDOM}"
            paired_log="$run_dir/reports/${bucket}_alignment${alignment}.${campaign_id}.${attempt}.log"
            "$PYTHON" "$BENCH" \
                --workload "$workload" \
                --alignment "$alignment" \
                --sessions "$SESSIONS" \
                --warmup "$WARMUP" \
                --repeat "$REPEAT" \
                --campaign-id "$campaign_id" \
                --log-path "$paired_log" \
                --output "$result" \
                2>&1 | tee "$paired_log"
            validate_result "$result" "$workload" "$alignment"
        fi
    done

    "$PYTHON" "$INVENTORY" \
        --expected-alignment "$alignment" \
        --campaign-id "$campaign_id" \
        --require-asm \
        "$run_dir"
done

"$PYTHON" "$SUMMARIZER" --manifest "$MANIFEST" --campaign alignment
