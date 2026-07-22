#!/usr/bin/env bash
set -euo pipefail

# Collect the exact four edge-mask suites for one selected alignment. Invoke
# only through /home/qinhaiyan/glm52-goal-runs/with_all_gpus_lock.sh and only
# after run_graph_checks.sh has completed for the same campaign/alignment.
ROOT=/home/qinhaiyan/glm52-goal-runs/07-moe_w2_decode_kernel/kernel-harness
SGLANG=/home/qinhaiyan/glm52-goal-runs/07-moe_w2_decode_kernel/sglang
DEEP_GEMM_OVERLAY="$SGLANG/build/deep-gemm-stock-0.1.4.post1"
PYTHON="$ROOT/.venv/bin/python"
TARGET="$ROOT/profile/moe-w2-packed-baseline/harness/edge_mask_correctness.py"
EVIDENCE="$ROOT/evidence/glm52_prod_07_moe_w2_decode_kernel"
SUMMARIZER="$EVIDENCE/summarize_paired.py"
VALIDATOR="$EVIDENCE/validate_leaf_evidence.py"
MANIFEST="$EVIDENCE/alignment_campaign_manifest.json"
ALIGNMENT="${MOE_W2_ALIGNMENT:?set MOE_W2_ALIGNMENT to the selected alignment}"

if [[ "${CUDA_VISIBLE_DEVICES:-}" != "0,1,2,3" ]]; then
    echo "run_edge_checks.sh requires with_all_gpus_lock.sh" >&2
    exit 64
fi
case "$ALIGNMENT" in
    16|32|64|96|128) ;;
    *) echo "invalid MOE_W2_ALIGNMENT=$ALIGNMENT" >&2; exit 64 ;;
esac
if [[ -n "${MOE_W2_NUM_SMS:-}" ]]; then
    echo "SM-reservation edge checks are disabled until an SMS campaign is selected" >&2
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

campaign_id=$("$PYTHON" "$SUMMARIZER" \
    --manifest "$MANIFEST" --print-campaign-id --require-measurement-head)
attempt="edge_${campaign_id}_$(date -u +%Y%m%dT%H%M%SZ)_$$_${RANDOM}"
result_dir="$RUN_DIR/analysis/edge/$attempt"
report_dir="$RUN_DIR/reports/$attempt"
mkdir -p "$RUN_DIR/analysis/edge" "$RUN_DIR/reports"
mkdir "$result_dir" "$report_dir"

for bucket in m16 m32 m16_current_source_m5 m32_current_source_m9; do
    workload="moe_w2_grouped_decode_${bucket}"
    result="$result_dir/${workload}_alignment${ALIGNMENT}.json"
    log="$report_dir/${workload}.log"
    "$PYTHON" "$TARGET" \
        --workload "$workload" \
        --alignment "$ALIGNMENT" \
        --output "$result" \
        2>&1 | tee "$log"
done

"$PYTHON" "$VALIDATOR" \
    --manifest "$MANIFEST" \
    --alignment "$ALIGNMENT" \
    --edge-root "$result_dir"

echo "edge attempt: $attempt"
echo "edge results: $result_dir"
echo "edge logs: $report_dir"
