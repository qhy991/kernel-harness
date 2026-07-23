#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/qinhaiyan/glm52-goal-runs/09-moe_w13_prefill/kernel-harness
SGLANG=/home/qinhaiyan/glm52-goal-runs/09-moe_w13_prefill/sglang
TASK=moe_w13_grouped_prefill_m4096
EVIDENCE=${ROOT}/serving_native/evidence/09_moe_w13_prefill

if [[ "${CUDA_VISIBLE_DEVICES:-}" != "0,1,2,3" ]]; then
  echo "invoke this script through with_all_gpus_lock.sh" >&2
  exit 64
fi

KH_HEAD=$(git -C "${ROOT}" rev-parse HEAD)
KH_STATUS=$(git -C "${ROOT}" status --short)
SGLANG_HEAD=$(git -C "${SGLANG}" rev-parse HEAD)
SGLANG_STATUS=$(git -C "${SGLANG}" status --short)

cd "${ROOT}"
mkdir -p "${EVIDENCE}/baselines" "${EVIDENCE}/experiments"
exec >"${EVIDENCE}/component_sweep.log" 2>&1

# The all-GPU wrapper owns physical GPUs 0-3. The production-ABI W13 component
# itself is single-rank, so expose one logical GPU while retaining the reservation.
export CUDA_VISIBLE_DEVICES=0
export SGLANG_ROOT="${SGLANG}"
export SGLANG_GLM52_OPT=0
export SGLANG_DEEPGEMM_PDL=1
export SGLANG_ENABLE_JIT_DEEPGEMM=1
export SGLANG_JIT_DEEPGEMM_PRECOMPILE=0
export SGLANG_JIT_DEEPGEMM_FAST_WARMUP=0
export DG_JIT_WITH_LINEINFO=0
export PYTHONNOUSERSITE=1

echo "Kernel-Harness HEAD: ${KH_HEAD}"
printf 'Kernel-Harness pre-run status:\n%s\n' "${KH_STATUS:-<clean>}"
echo "SGLang HEAD: ${SGLANG_HEAD}"
printf 'SGLang pre-run status:\n%s\n' "${SGLANG_STATUS:-<clean>}"
sha256sum \
  serving_native/runner.py \
  serving_native/workloads.py \
  serving_native/fixtures/moe_w13_grouped_prefill_m4096_ep8_contract.json \
  serving_native/candidates/reference.py \
  serving_native/candidates/_moe_w13_contig_psum.py \
  serving_native/candidates/moe_w13_contig_psum.py \
  serving_native/candidates/moe_w13_contig_psum_expected_none.py \
  serving_native/candidates/moe_w13_contig_psum_zero_padding.py \
  serving_native/candidates/moe_w13_contig_psum_mnk.py \
  "${SGLANG}/python/sglang/srt/layers/deep_gemm_wrapper/entrypoint.py"

.venv/bin/python testbench/bin/check_env.py
nvidia-smi -i 0 \
  --query-gpu=index,uuid,name,clocks.current.sm,clocks.current.memory,pstate \
  --format=csv,noheader

for repeat_id in 1 2 3; do
  serving_native/run.sh "${TASK}" \
    --candidate serving_native/candidates/reference.py \
    --warmup 3 --repeat 10 \
    --output \
    "serving_native/evidence/09_moe_w13_prefill/baselines/identity_pair_${repeat_id}.json"
done

for candidate in \
  moe_w13_contig_psum \
  moe_w13_contig_psum_expected_none \
  moe_w13_contig_psum_zero_padding \
  moe_w13_contig_psum_mnk; do
  serving_native/run.sh "${TASK}" \
    --candidate "serving_native/candidates/${candidate}.py" \
    --warmup 3 --repeat 10 \
    --output \
    "serving_native/evidence/09_moe_w13_prefill/experiments/${candidate}_probe.json"
done

.venv/bin/python "${EVIDENCE}/summarize_component.py"
