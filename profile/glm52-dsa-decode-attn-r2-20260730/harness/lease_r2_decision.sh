#!/usr/bin/env bash
# Round-2 dsa_decode_attn decision lease.
#
# The two B200s in this host are not interchangeable (installed-stock M16
# graph-leaf medians differ by ~7% at identical clocks), so the ENTIRE decision
# dataset -- every null, every baseline arm, every candidate arm, both buckets --
# has to live inside one lease on one physical GPU.  This script is that lease.
# It must be invoked through with_hotspot_gpu.sh, never directly.
set -euo pipefail

HARNESS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROUND="$(dirname "$HARNESS")"
EV="$ROUND/evidence"
PY="${KERNEL_HARNESS_PYTHON:?}"
A=p1_consumer_scale__combine_c2_bucket_stages          # frozen stack (denominator)
B=r2a_prologue_overlap__combine_c2_bucket_stages       # round-2 candidate

: "${GLM52_PHYSICAL_GPU:?must run through with_hotspot_gpu.sh}"
export SGLANG_ROOT=/home/qinhaiyan/glm52-hotspot-goal-runs/worktrees/dsa-decode-attn/sglang
mkdir -p "$EV"

echo "== lease on physical GPU $GLM52_PHYSICAL_GPU ($GLM52_PHYSICAL_GPU_UUID)"
nvidia-smi -i "$GLM52_PHYSICAL_GPU" \
  --query-gpu=timestamp,uuid,pstate,clocks.sm,clocks.mem,temperature.gpu \
  --format=csv,noheader | tee "$EV/lease_gpu_open.txt"

step() { echo; echo "== $*"; }

# 1. Correctness first: a candidate that is not bit-exact cannot be timed.
step "correctness: 17-case adversarial matrix, candidate vs installed stock"
for m in 16 32; do
  "$PY" "$HARNESS/validate_matrix_stack.py" --m "$m" --variant "$B" \
    --output "$EV/correctness_m${m}.json"
done

# 2. Graph-only behavioural contract: eager must fall back to stock with zero
#    provider launches; capture must select the candidate.
step "graph-only selection contract"
for m in 16 32; do
  "$PY" "$HARNESS/probe_graph_only_stack.py" --m "$m" --variant "$B" \
    --output "$EV/graph_only_m${m}.json"
done

# 3. Same-binary nulls bound what any ratio may be read as signal.  Both arms,
#    both buckets, identical binaries in A and B.
step "same-binary nulls"
for m in 16 32; do
  "$PY" "$HARNESS/measure_stack_pair.py" --m "$m" --a-variant "$A" --b-variant "$A" \
    --replays-per-observation 20 --output "$EV/null_AA_m${m}.json"
  "$PY" "$HARNESS/measure_stack_pair.py" --m "$m" --a-variant "$B" --b-variant "$B" \
    --replays-per-observation 20 --output "$EV/null_BB_m${m}.json"
done

# 4. THE DECIDING INSTRUMENT: candidate against the frozen P1+c2 stack, measured
#    directly as a paired provider-vs-provider run so the preallocated-workspace
#    placement term cancels.  Ratio is a/b, so >=1.03 means the candidate wins.
step "decision: frozen stack (A) vs candidate (B)"
for m in 16 32; do
  "$PY" "$HARNESS/measure_stack_pair.py" --m "$m" --a-variant "$A" --b-variant "$B" \
    --replays-per-observation 20 --output "$EV/gate_AvsB_m${m}.json"
done

# 5. Second denominator, measured not derived: each arm against installed stock,
#    plus the stock-vs-stock instrument null.
step "report: each arm vs installed stock (+ stock-stock null)"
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

step "lease close"
nvidia-smi -i "$GLM52_PHYSICAL_GPU" \
  --query-gpu=timestamp,uuid,pstate,clocks.sm,clocks.mem,temperature.gpu \
  --format=csv,noheader | tee "$EV/lease_gpu_close.txt"
df -h / | tail -1
echo "decision dataset complete on GPU $GLM52_PHYSICAL_GPU_UUID"
