#!/usr/bin/env bash
set -euo pipefail

HARNESS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
EVIDENCE_DIR="${HARNESS_ROOT}/serving_native/evidence/19_moe_w13_decode_kernel"
SGLANG_TREE="/home/qinhaiyan/glm52-goal-runs/19-moe_w13_decode_kernel/sglang"
CANDIDATE="${HARNESS_ROOT}/serving_native/candidates/moe_w13_deepgemm_policy.py"

export CUDA_VISIBLE_DEVICES=0
export SGLANG_ROOT="${SGLANG_TREE}"
export PYTHONPATH="${SGLANG_TREE}/python:${HARNESS_ROOT}"
export SGLANG_JIT_DEEPGEMM_PRECOMPILE=0
export SGLANG_DG_CACHE_DIR="${EVIDENCE_DIR}/policy_jit_cache"
export DG_JIT_DEBUG=0
export DG_PRINT_CONFIGS=1
export DG_JIT_PRINT_COMPILER_COMMAND=0
export DG_JIT_PTXAS_VERBOSE=0
export DG_JIT_WITH_LINEINFO=0
export DG_JIT_DUMP_PTX=0
export DG_JIT_DUMP_SASS=0

mkdir -p "${EVIDENCE_DIR}/raw" "${SGLANG_DG_CACHE_DIR}"
nvidia-smi --query-gpu=index,uuid,name,pci.bus_id,clocks.sm,clocks.mem,power.draw \
  --format=csv,noheader > "${EVIDENCE_DIR}/raw/policy_gpu_inventory.csv"

for block_m in 128 64 32 96; do
  export GLM52_W13_BLOCK_M="${block_m}"
  export GLM52_W13_NUM_SMS=148
  export GLM52_W13_PDL=0
  for bucket in m16 m32; do
    task="moe_w13_grouped_nvfp4_decode_${bucket}"
    stem="nvfp4_policy_keyed_bm${block_m}_sms148_${bucket}"
    "${HARNESS_ROOT}/serving_native/run.sh" "${task}" \
      --candidate "${CANDIDATE}" \
      --warmup 5 --repeat 30 \
      --output "${EVIDENCE_DIR}/raw/${stem}.json" \
      > "${EVIDENCE_DIR}/raw/${stem}.log" 2>&1
  done
done
