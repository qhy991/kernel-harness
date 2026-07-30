#!/usr/bin/env bash
# Round-2 "also report vs stock" lease.
#
# The plan gates the candidate against the frozen P1+c2 stack and asks the round
# to *also* report against installed stock.  That is a different comparison set
# (provider vs installed stock carries a workspace-placement term the
# stack-vs-stack pairing cancels), so it gets its own complete single-lease
# dataset: the stock-vs-stock instrument null plus each arm against stock, both
# buckets.  Deriving these by dividing two stock-relative runs is exactly what
# the campaign's placement finding forbids.
set -euo pipefail

HARNESS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROUND="$(dirname "$HARNESS")"
EV="$ROUND/evidence/vs_stock"
PY="${KERNEL_HARNESS_PYTHON:?}"
A=p1_consumer_scale__combine_c2_bucket_stages
B=r2a_prologue_overlap__combine_c2_bucket_stages

: "${GLM52_PHYSICAL_GPU:?must run through with_hotspot_gpu.sh}"
export SGLANG_ROOT=/home/qinhaiyan/glm52-hotspot-goal-runs/worktrees/dsa-decode-attn/sglang
mkdir -p "$EV"
echo "== vs-stock lease on GPU $GLM52_PHYSICAL_GPU ($GLM52_PHYSICAL_GPU_UUID)"

for m in 16 32; do
  "$PY" "$HARNESS/measure_paired_stack.py" --m "$m" --comparison stock_stock \
    --lanes graph_gate --replays-per-observation 20 \
    --output "$EV/null_stock_m${m}.json"
  "$PY" "$HARNESS/measure_paired_stack.py" --m "$m" --comparison stock_provider \
    --variant "$A" --lanes graph_gate --replays-per-observation 20 \
    --output "$EV/stock_vs_frozen_m${m}.json"
  "$PY" "$HARNESS/measure_paired_stack.py" --m "$m" --comparison stock_provider \
    --variant "$B" --lanes graph_gate --replays-per-observation 20 \
    --output "$EV/stock_vs_candidate_m${m}.json"
done

nvidia-smi -i "$GLM52_PHYSICAL_GPU" \
  --query-gpu=timestamp,uuid,pstate,clocks.sm,clocks.mem,temperature.gpu \
  --format=csv,noheader | tee "$EV/lease_gpu_close.txt"
df -h / | tail -1
echo "vs-stock dataset complete on GPU $GLM52_PHYSICAL_GPU_UUID"
