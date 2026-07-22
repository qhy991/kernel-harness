#!/usr/bin/env bash
set -euo pipefail

# Run only after the alignment campaign has selected a candidate. The caller
# must hold with_all_gpus_lock.sh for this entire script.
ROOT=/home/qinhaiyan/glm52-goal-runs/07-moe_w2_decode_kernel/kernel-harness
SGLANG=/home/qinhaiyan/glm52-goal-runs/07-moe_w2_decode_kernel/sglang
DEEP_GEMM_OVERLAY="$SGLANG/build/deep-gemm-stock-0.1.4.post1"
PYTHON="$ROOT/.venv/bin/python"
TARGET="$ROOT/profile/moe-w2-packed-baseline/harness/graph_replay.py"
EVIDENCE="$ROOT/evidence/glm52_prod_07_moe_w2_decode_kernel"
SUMMARIZER="$EVIDENCE/summarize_paired.py"
INVENTORY="$EVIDENCE/inventory_jit_cache.py"
MANIFEST="$EVIDENCE/alignment_campaign_manifest.json"
ALIGNMENT="${MOE_W2_ALIGNMENT:?set MOE_W2_ALIGNMENT to the selected alignment}"

if [[ "${CUDA_VISIBLE_DEVICES:-}" != "0,1,2,3" ]]; then
    echo "run_graph_checks.sh requires with_all_gpus_lock.sh" >&2
    exit 64
fi
case "$ALIGNMENT" in
    16|32|64|96|128) ;;
    *) echo "invalid MOE_W2_ALIGNMENT=$ALIGNMENT" >&2; exit 64 ;;
esac
if [[ -n "${MOE_W2_NUM_SMS:-}" ]]; then
    echo "SM-reservation graph checks are disabled until an SMS campaign is selected" >&2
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
mkdir -p "$RUN_DIR/analysis/graph" "$RUN_DIR/reports"

# Graph evidence must consume the already inventoried candidate cache rather
# than silently compiling against a different cache or ABI.
"$PYTHON" "$INVENTORY" \
    --expected-alignment "$ALIGNMENT" \
    --campaign-id "$campaign_id" \
    --require-asm \
    "$RUN_DIR"

validate_graph() {
    local result="$1"
    local workload="$2"
    "$PYTHON" "$SUMMARIZER" \
        --manifest "$MANIFEST" \
        --validate-graph-artifact "$result" \
        --expected-workload "$workload" \
        --expected-alignment "$ALIGNMENT"
}

for bucket in m16 m32 m16_current_source_m5 m32_current_source_m9; do
    workload="moe_w2_grouped_decode_${bucket}"
    result="$RUN_DIR/analysis/graph/${bucket}_alignment${ALIGNMENT}.json"
    if [[ -e "$result" ]]; then
        validate_graph "$result" "$workload"
        continue
    fi
    attempt="$(date -u +%Y%m%dT%H%M%SZ)-$$-${RANDOM}"
    graph_log="$RUN_DIR/reports/graph_${bucket}_alignment${ALIGNMENT}.${campaign_id}.${attempt}.log"
    "$PYTHON" "$TARGET" \
        --workload "$workload" \
        --alignment "$ALIGNMENT" \
        --replays 30 \
        --campaign-id "$campaign_id" \
        --log-path "$graph_log" \
        --output "$result" \
        2>&1 | tee "$graph_log"
    validate_graph "$result" "$workload"
done
