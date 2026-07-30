#!/usr/bin/env bash
# Round-2 decision lease, run 2 -- independent replication with the workspace
# placement term removed.
#
# Run 1 and the nsys characterization disagreed at M32: nsys (one lease, one
# GPU, 5 graph replays) put the main kernel 1.54 us faster and the main+combine
# wall 1.54 us faster (1.059x) at M32, while run 1's paired event gate read
# 1.000x there.  Run 1's two arms held *different* o_accum addresses, which is
# a nuisance term a same-binary null cannot detect because both null arms share
# one allocation.  The provider now hands every arm in the process one shared
# workspace set, so a paired ratio is strictly about the kernels' machine code.
#
# This is a complete, self-contained decision dataset: both same-binary nulls
# and both gated buckets, all inside one lease on one GPU.  It is compared
# against run 1 rather than replacing it.
set -euo pipefail

HARNESS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROUND="$(dirname "$HARNESS")"
EV="$ROUND/evidence/run2"
PY="${KERNEL_HARNESS_PYTHON:?}"
A=p1_consumer_scale__combine_c2_bucket_stages
B=r2a_prologue_overlap__combine_c2_bucket_stages

: "${GLM52_PHYSICAL_GPU:?must run through with_hotspot_gpu.sh}"
export SGLANG_ROOT=/home/qinhaiyan/glm52-hotspot-goal-runs/worktrees/dsa-decode-attn/sglang
mkdir -p "$EV"
echo "== decision run 2 on GPU $GLM52_PHYSICAL_GPU ($GLM52_PHYSICAL_GPU_UUID)"

for m in 16 32; do
  "$PY" "$HARNESS/measure_stack_pair.py" --m "$m" --a-variant "$A" --b-variant "$A" \
    --replays-per-observation 20 --output "$EV/null_AA_m${m}.json"
  "$PY" "$HARNESS/measure_stack_pair.py" --m "$m" --a-variant "$B" --b-variant "$B" \
    --replays-per-observation 20 --output "$EV/null_BB_m${m}.json"
done
for m in 16 32; do
  "$PY" "$HARNESS/measure_stack_pair.py" --m "$m" --a-variant "$A" --b-variant "$B" \
    --replays-per-observation 20 --output "$EV/gate_AvsB_m${m}.json"
done

nvidia-smi -i "$GLM52_PHYSICAL_GPU" \
  --query-gpu=timestamp,uuid,pstate,clocks.sm,clocks.mem,temperature.gpu \
  --format=csv,noheader | tee "$EV/lease_gpu_close.txt"
df -h / | tail -1
echo "decision run 2 complete on GPU $GLM52_PHYSICAL_GPU_UUID"
