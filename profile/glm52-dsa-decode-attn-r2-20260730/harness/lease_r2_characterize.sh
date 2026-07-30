#!/usr/bin/env bash
# Round-2 characterization lease.
#
# The decision lease already settled the gate: r2a clears >=1.03 against the
# frozen P1+c2 stack at M16 by a wide margin (containing 1.0963-1.0984, leaf
# 1.0919-1.0980; 2.0 us off a 22.7 us chain) and is neutral at M32 (0.07-0.17
# us, inside the null).  This lease answers the two remaining honest questions,
# both inside one lease on one GPU:
#
#   1. WHERE did the M16 saving land, and why does the same mechanism buy
#      nothing at M32 -- is the main kernel faster at M32 at all, or is the fill
#      already hidden there?  (Nsys per-kernel durations for the frozen stack
#      and the candidate, both buckets.)
#   2. What is each arm worth against *installed stock*, measured directly
#      rather than derived from two stock-relative runs.  (The plan asks the
#      round to also report vs stock; the workspace-placement term means this
#      must be its own measured comparison set.)
set -euo pipefail

HARNESS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROUND="$(dirname "$HARNESS")"
EV="$ROUND/evidence"
PY="${KERNEL_HARNESS_PYTHON:?}"
A=p1_consumer_scale__combine_c2_bucket_stages
B=r2a_prologue_overlap__combine_c2_bucket_stages
COMBINE_SYMBOL=infini_kernel_glm52_flashmla_sparse_decode_combine_c2_bucket_stages

: "${GLM52_PHYSICAL_GPU:?must run through with_hotspot_gpu.sh}"
export SGLANG_ROOT=/home/qinhaiyan/glm52-hotspot-goal-runs/worktrees/dsa-decode-attn/sglang
mkdir -p "$EV"
echo "== characterization lease on GPU $GLM52_PHYSICAL_GPU ($GLM52_PHYSICAL_GPU_UUID)"

# 1. Nsys per-kernel chain for both arms, both buckets, same GPU and lease.
for arm in "$A" "$B"; do
  MAIN_SYMBOL="infini_kernel_glm52_flashmla_sparse_decode_${arm%%__*}_main"
  for m in 16 32; do
    echo "### ${arm} m=${m} nsys device chain ###"
    rep="$EV/chain_${arm%%__*}_m${m}"
    rm -f "${rep}.nsys-rep" "${rep}.sqlite"
    nsys profile --trace=cuda,nvtx --cuda-graph-trace=node \
      --force-overwrite=true --output "$rep" \
      "$PY" "$HARNESS/trace_chain_stack.py" --m "$m" --variant "$arm" \
      --graph-replays 5 >"${rep}.trace_stdout.log" 2>&1
    "$PY" "$HARNESS/summarize_nsys.py" --m "$m" --report "${rep}.nsys-rep" \
      --candidate-main-symbol "$MAIN_SYMBOL" \
      --candidate-combine-symbol "$COMBINE_SYMBOL" \
      --output "${rep}_summary.json"
  done
done

# 2. Each arm against installed stock, plus the stock-vs-stock instrument null.
for m in 16 32; do
  "$PY" "$HARNESS/measure_paired_stack.py" --m "$m" --comparison stock_stock \
    --lanes graph_gate --replays-per-observation 20 \
    --output "$EV/null_stock_m${m}.json"
  for arm in "$A" "$B"; do
    tag=$([ "$arm" = "$A" ] && echo frozen || echo candidate)
    "$PY" "$HARNESS/measure_paired_stack.py" --m "$m" --comparison stock_provider \
      --variant "$arm" --lanes graph_gate --replays-per-observation 20 \
      --output "$EV/stock_vs_${tag}_m${m}.json"
  done
done

nvidia-smi -i "$GLM52_PHYSICAL_GPU" \
  --query-gpu=timestamp,uuid,pstate,clocks.sm,clocks.mem,temperature.gpu \
  --format=csv,noheader | tee "$EV/lease_char_close.txt"
df -h / | tail -1
echo "characterization complete on GPU $GLM52_PHYSICAL_GPU_UUID"
