#!/usr/bin/env bash
# Region-headroom ceiling probe for the MoE SwiGLU+packed-quant decode node.
# One lease, all four expected-M buckets, one process per bucket.
set -euo pipefail

ROOT=/home/qinhaiyan/glm52-hotspot-goal-runs/worktrees/moe-swiglu-decode/kernel-harness
SGLANG_ROOT=/home/qinhaiyan/glm52-hotspot-goal-runs/worktrees/moe-swiglu-decode/sglang
TASK_ROOT=/home/qinhaiyan/glm52-hotspot-goal-runs/tasks/moe_swiglu_quant_decode_r2
PY="${KERNEL_HARNESS_PYTHON:-/home/qinhaiyan/miniconda3/envs/sglang/bin/python}"

export SGLANG_ROOT
export PYTHONPATH="${SGLANG_ROOT}/python:${ROOT}:${PYTHONPATH:-}"
export SGLANG_GLM52_OPT=0
export SGLANG_MASKED_GEMM_FAST_ACT=0
export SGLANG_OPT_USE_JIT_EP_ACTIVATION=1
export SGLANG_DEEPGEMM_PDL=1
export SGLANG_GLM52_OPT_HIT_FILE=""

out_dir="${TASK_ROOT}/evidence/ceiling_probe_balanced"
mkdir -p "${out_dir}"

for em in 4 5 8 9; do
  echo "=== expected_m=${em} ==="
  "${PY}" "${ROOT}/serving_native/moe_swiglu_region_ceiling_probe.py" \
    --expected-m "${em}" \
    --series 3 \
    --pairs 40 \
    --warmup 6 \
    --output "${out_dir}/ceiling_em${em}.json"
done

df -BG / | tail -1
echo "CEILING PROBE COMPLETE"
