#!/usr/bin/env bash
# One-lease FlashMLA prefill evidence set.
#
# Leaf and containing-region gates must be comparable, and paired B200 ratios
# are not portable across physical GPUs on this host, so every lane in a claim
# runs inside a single with_hotspot_gpu.sh lease on one device.
set -euo pipefail

HARNESS=/home/qinhaiyan/glm52-hotspot-goal-runs/worktrees/flashmla-prefill/kernel-harness
SGLANG=/home/qinhaiyan/glm52-hotspot-goal-runs/worktrees/flashmla-prefill/sglang/python
EVIDENCE=/home/qinhaiyan/glm52-hotspot-goal-runs/tasks/flashmla_prefill_ptx_r1/evidence
PY=/home/qinhaiyan/miniconda3/envs/sglang/bin/python
# All three locked prefill extents are measured and all three gate: the
# selected candidate (b3_b5_native_exact) clears 1.03 at every one.
MS="${MS:-1024 2048 4096}"
GATE_MS="${GATE_MS:-$MS}"
VARIANT="${VARIANT:-b3_b5_native_exact}"
SERIES="${SERIES:-3}"
PAIRS="${PAIRS:-50}"

export PYTHONPATH="$SGLANG${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$EVIDENCE"
cd "$HARNESS"

echo "== physical GPU: ${GLM52_PHYSICAL_GPU:-?} ${GLM52_PHYSICAL_GPU_UUID:-?} =="
nvidia-smi --query-gpu=name,uuid,clocks.sm,clocks.max.sm,power.limit \
    --format=csv,noheader \
    | grep -F "${GLM52_PHYSICAL_GPU_UUID:-}" | sed 's/^/   /'

echo "== leaf gate (candidate vs stock, identity control, same-binary null) =="
"$PY" serving_native/flashmla_prefill_leaf_gpu_contract.py \
    --m $MS --gate-m $GATE_MS --candidate-variant "$VARIANT" \
    --series "$SERIES" --pairs "$PAIRS" --keep-raw \
    --out "$EVIDENCE/leaf_all_buckets.json"

echo "== containing-region gate + graph-only dispatch policy =="
"$PY" serving_native/flashmla_prefill_graph_only_gpu_contract.py \
    --m $GATE_MS --variant "$VARIANT" --series "$SERIES" --pairs "$PAIRS" --keep-raw \
    --out "$EVIDENCE/region_all_buckets.json"

echo "== done =="
