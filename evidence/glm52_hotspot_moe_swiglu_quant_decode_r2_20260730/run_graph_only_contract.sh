#!/usr/bin/env bash
# Graph-only MoE SwiGLU/quant contract: all four expected-M buckets, one lease.
set -euo pipefail

ROOT=/home/qinhaiyan/glm52-hotspot-goal-runs/worktrees/moe-swiglu-decode/kernel-harness
SGLANG_ROOT=/home/qinhaiyan/glm52-hotspot-goal-runs/worktrees/moe-swiglu-decode/sglang
TASK_ROOT=/home/qinhaiyan/glm52-hotspot-goal-runs/tasks/moe_swiglu_quant_decode_r2
PY="${KERNEL_HARNESS_PYTHON:-/home/qinhaiyan/miniconda3/envs/sglang/bin/python}"

export SGLANG_ROOT
export PYTHONPATH="${SGLANG_ROOT}/python:${ROOT}:${PYTHONPATH:-}"

out_dir="${TASK_ROOT}/evidence/graph_only_contract"
mkdir -p "${out_dir}"

for em in "$@"; do
  echo "=== expected_m=${em} ==="
  "${PY}" "${ROOT}/serving_native/moe_swiglu_graph_only_gpu_contract.py" \
    --expected-m "${em}" \
    --series 3 \
    --pairs 40 \
    --warmup 6 \
    --output "${out_dir}/contract_em${em}.json"
done

df -BG / | tail -1
echo "GRAPH-ONLY CONTRACT COMPLETE"
