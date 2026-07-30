#!/usr/bin/env bash
# One GPU lease: the decisive additive-win measurement for r4 hypothesis 2.
#
# Everything is in one lease so the null control, the frozen-stack denominator
# and the candidate are all measured on the same physical GPU under the same
# clocks (this host's two B200s are not interchangeable).
#
# Order (decisive first, so a mid-lease GPU hiccup still leaves the key result):
#   1. c3-vs-c2 provider pair == "vs frozen P1+combine_c2 stack": the additive
#      graph win (containing + leaf). a/b = c2_time/c3_time, so >=1.03 means c3
#      is faster than the frozen combine. THIS decides selection.
#   2. same-binary provider-pair nulls (c2-vs-c2, c3-vs-c3) per bucket -> the
#      resolution bound for the c3-vs-c2 claim.
#   3. c2-vs-identity provider pair: reproduce combine-r1's ~1.06-1.22 (c2 over
#      P1+stock-combine) as a harness-faithfulness check on this GPU.
#
# K=20 replays/observation is the round-2 instrument; the 1.03 gate is unchanged.
# All variants JIT-build from frozen FlashMLA a168813 source (USE_PREBUILT unset).
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="${KERNEL_HARNESS_PYTHON:?}"
export SGLANG_ROOT=/home/qinhaiyan/glm52-hotspot-goal-runs/worktrees/flashmla-sparse-decode/sglang
unset GLM52_FLASHMLA_USE_PREBUILT GLM52_FLASHMLA_PREBUILT_SO 2>/dev/null || true

export GLM52_FLASHMLA_COMBINE_VARIANT=combine_c2_bucket_stages
"$PY" harness/preflight.py --output evidence/preflight_gate.json

for m in 16 32; do
  echo "### DECISIVE: c3-vs-c2 (vs frozen stack) graph gate, m=${m} ###"
  "$PY" harness/measure_provider_pair.py \
    --m "$m" --a-variant combine_c2_bucket_stages --b-variant combine_c3_head_split \
    --series 3 --pairs 100 --replays-per-observation 20 \
    --output "evidence/c3_vs_c2_graph_gate_m${m}.json"
done

for m in 16 32; do
  echo "### same-binary null c2-vs-c2, K=20, m=${m} ###"
  "$PY" harness/measure_provider_pair.py \
    --m "$m" --a-variant combine_c2_bucket_stages --b-variant combine_c2_bucket_stages \
    --series 3 --pairs 100 --replays-per-observation 20 \
    --output "evidence/null_c2_c2_m${m}.json"

  echo "### same-binary null c3-vs-c3, K=20, m=${m} ###"
  "$PY" harness/measure_provider_pair.py \
    --m "$m" --a-variant combine_c3_head_split --b-variant combine_c3_head_split \
    --series 3 --pairs 100 --replays-per-observation 20 \
    --output "evidence/null_c3_c3_m${m}.json"
done

for m in 16 32; do
  echo "### faithfulness: c2-vs-identity (c2 over P1+stock-combine), m=${m} ###"
  "$PY" harness/measure_provider_pair.py \
    --m "$m" --a-variant combine_identity --b-variant combine_c2_bucket_stages \
    --series 3 --pairs 100 --replays-per-observation 20 \
    --output "evidence/c2_vs_identity_m${m}.json"
done
echo "### r4 gate lease complete ###"