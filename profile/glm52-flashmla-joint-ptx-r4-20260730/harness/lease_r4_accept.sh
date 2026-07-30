#!/usr/bin/env bash
# One GPU lease: full acceptance evidence for the c3 candidate, run only if the
# decisive c3-vs-c2 gate already cleared >=1.03. Mandatory PASS gates first, then
# the diagnostic eager lanes and the Nsys device chain.
#
#   1. correctness: bitwise exact vs installed stock at both buckets.
#   2. graph-only contract: eager containing falls back with zero provider
#      launches; graph capture selects the candidate.
#   3. graph gate vs installed stock (containing + leaf): the formal >=1.03 pass.
#   4. eager lanes (diagnostic only under graph-only).
#   5. Nsys device chain: exactly one prefixed main + one prefixed c3 combine.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="${KERNEL_HARNESS_PYTHON:?}"
export SGLANG_ROOT=/home/qinhaiyan/glm52-hotspot-goal-runs/worktrees/flashmla-sparse-decode/sglang
unset GLM52_FLASHMLA_USE_PREBUILT GLM52_FLASHMLA_PREBUILT_SO 2>/dev/null || true
export GLM52_FLASHMLA_COMBINE_VARIANT=combine_c3_head_split

MAIN_SYMBOL="infini_kernel_glm52_flashmla_sparse_decode_p1_consumer_scale_main"
COMBINE_SYMBOL="infini_kernel_glm52_flashmla_sparse_decode_combine_c3_head_split"

"$PY" harness/preflight.py --output evidence/preflight_accept.json

for m in 16 32; do
  echo "### c3 correctness matrix vs installed stock, m=${m} ###"
  "$PY" harness/validate_matrix.py --m "$m" \
    --output "evidence/c3_correctness_m${m}.json"
done

for m in 16 32; do
  echo "### c3 graph-only selection contract, m=${m} ###"
  "$PY" harness/probe_graph_only.py --m "$m" \
    --output "evidence/c3_graph_only_contract_m${m}.json"
done

for m in 16 32; do
  echo "### c3 graph gate vs installed stock (containing + leaf), m=${m} ###"
  "$PY" harness/measure_paired.py \
    --m "$m" --comparison stock_provider --lanes graph_gate \
    --series 3 --pairs 100 --replays-per-observation 20 \
    --output "evidence/c3_vs_stock_graph_gate_m${m}.json"
done

for m in 16 32; do
  echo "### c3 eager lanes (diagnostic under graph-only), m=${m} ###"
  "$PY" harness/measure_paired.py \
    --m "$m" --comparison stock_provider --lanes eager \
    --series 3 --pairs 100 --replays-per-observation 20 \
    --output "evidence/c3_eager_k20_m${m}.json"
done

for m in 16 32; do
  echo "### c3 nsys device chain, m=${m} ###"
  rep="evidence/c3_chain_m${m}"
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
    --output "evidence/c3_chain_m${m}_summary.json"
done
echo "### r4 acceptance lease complete ###"