#!/usr/bin/env bash
# One GPU lease: characterize the rejected c3 candidate honestly.
#
# The decisive c3-vs-c2 graph gate already measured ~1.00 (no additive win vs the
# frozen stack). This lease answers the two remaining honest questions:
#   1. Is c3 a legitimate candidate (bitwise exact vs installed stock), rejected
#      only on no-gain -- or is it a broken kernel? (correctness matrix)
#   2. WHY did doubling occupancy not move the chain: did c3's combine get faster
#      in isolation but stay hidden behind the main via PDL, or did the extra
#      warps not speed the combine at all? (Nsys per-kernel durations for c2 and
#      c3 in the same lease on the same GPU)
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="${KERNEL_HARNESS_PYTHON:?}"
export SGLANG_ROOT=/home/qinhaiyan/glm52-hotspot-goal-runs/worktrees/flashmla-sparse-decode/sglang
unset GLM52_FLASHMLA_USE_PREBUILT GLM52_FLASHMLA_PREBUILT_SO 2>/dev/null || true

MAIN_SYMBOL="infini_kernel_glm52_flashmla_sparse_decode_p1_consumer_scale_main"

export GLM52_FLASHMLA_COMBINE_VARIANT=combine_c3_head_split
"$PY" harness/preflight.py --output evidence/preflight_char.json

for m in 16 32; do
  echo "### c3 correctness matrix vs installed stock, m=${m} ###"
  "$PY" harness/validate_matrix.py --m "$m" \
    --output "evidence/c3_correctness_m${m}.json"
done

# Nsys per-kernel chain for both the frozen combine and c3, same GPU/lease.
for variant in combine_c2_bucket_stages combine_c3_head_split; do
  export GLM52_FLASHMLA_COMBINE_VARIANT="$variant"
  COMBINE_SYMBOL="infini_kernel_glm52_flashmla_sparse_decode_${variant}"
  for m in 16 32; do
    echo "### ${variant} m=${m} nsys device chain ###"
    rep="evidence/${variant}_chain_m${m}"
    rm -f "${rep}.nsys-rep" "${rep}.sqlite"
    nsys profile \
      --trace=cuda,nvtx \
      --cuda-graph-trace=node \
      --force-overwrite=true \
      --output "$rep" \
      "$PY" harness/trace_chain.py --m "$m" --graph-replays 5 \
      >"${rep}.trace_stdout.log" 2>&1
    "$PY" harness/summarize_nsys.py \
      --m "$m" \
      --report "${rep}.nsys-rep" \
      --candidate-main-symbol "$MAIN_SYMBOL" \
      --candidate-combine-symbol "$COMBINE_SYMBOL" \
      --output "evidence/${variant}_chain_m${m}_summary.json"
  done
done
echo "### r4 characterization lease complete ###"