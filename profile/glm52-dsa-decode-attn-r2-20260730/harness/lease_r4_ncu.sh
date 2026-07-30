#!/usr/bin/env bash
# One GPU lease: the concrete survivor question for r4 hypothesis 2.
#
# What limits the frozen combine_c2 kernel at 7.97us both buckets -- is it
# latency/occupancy-bound (few eligible warps, high long-scoreboard, sub-peak
# memory throughput -> raising warp-level parallelism via a head_dim split could
# help) or memory-bandwidth-saturated / launch-drain-bound (-> no headroom)?
#
# Captures --set full for the combine kernel only, at a warmed steady-state
# launch, at both M buckets. --cache-control none keeps o_accum realistically
# L2-resident (it was just written by the preceding main), instead of the
# flushed worst case. Parsing is done off-lease with --import.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="${KERNEL_HARNESS_PYTHON:?}"
export SGLANG_ROOT=/home/qinhaiyan/glm52-hotspot-goal-runs/worktrees/flashmla-sparse-decode/sglang
export GLM52_FLASHMLA_COMBINE_VARIANT=combine_c2_bucket_stages

"$PY" harness/preflight.py --output evidence/preflight.json

mkdir -p reports
for m in 16 32; do
  echo "### NCU --set full: combine_c2 kernel, M${m}, warmed launch, cache-control none ###"
  ncu --set full \
      --cache-control none \
      --kernel-name "regex:combine_c2_bucket_stages" \
      --launch-skip 8 \
      --launch-count 1 \
      --target-processes all \
      -f -o "reports/ncu_combine_c2_m${m}" \
      "$PY" harness/ncu_probe.py --m "$m" --arm provider --iters 12
done
echo "### NCU captures complete ###"
ls -la reports/*.ncu-rep
