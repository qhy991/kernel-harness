#!/usr/bin/env bash
set -euo pipefail

# Invoke this entire script once through with_all_gpus_lock.sh. Results are
# four-rank diagnostics only and must never be reported as TP8/DP8/EP8.
ROOT=/home/qinhaiyan/glm52-goal-runs/09-moe_w13_prefill/kernel-harness
SGLANG=/home/qinhaiyan/glm52-goal-runs/09-moe_w13_prefill/sglang
DEEPEP_OVERLAY=${SGLANG}/build/deepep-overlay-goal09
EVIDENCE=${ROOT}/serving_native/evidence/09_moe_w13_prefill
EP4_DIR=${EVIDENCE}/ep4
EP4_LOG=${EVIDENCE}/ep4_campaign.log
IMPORT_IDENTITY=${EVIDENCE}/ep4_deepep_import_identity.txt
GPU_IDENTITY=${EVIDENCE}/ep4_gpu_identity.txt

if [[ "${CUDA_VISIBLE_DEVICES:-}" != "0,1,2,3" ]]; then
  echo "invoke this script through with_all_gpus_lock.sh" >&2
  exit 64
fi
for path in "${EP4_LOG}" "${IMPORT_IDENTITY}" "${GPU_IDENTITY}" "${EP4_DIR}"; do
  if [[ -e "${path}" || -L "${path}" ]]; then
    echo "refusing to overwrite EP4 evidence: ${path}" >&2
    exit 64
  fi
done

KH_HEAD=$(git -C "${ROOT}" rev-parse HEAD)
KH_STATUS=$(git -C "${ROOT}" status --short --untracked-files=all)
SGLANG_HEAD=$(git -C "${SGLANG}" rev-parse HEAD)
SGLANG_STATUS=$(git -C "${SGLANG}" status --short --untracked-files=all)
mkdir -p "${EP4_DIR}"
cd "${ROOT}"
exec >"${EP4_LOG}" 2>&1
export CUDA_VISIBLE_DEVICES=0,1,2,3
export SGLANG_ROOT="${SGLANG}"
export SGLANG_GLM52_OPT=0
export SGLANG_DEEPGEMM_PDL=1
export PYTHONNOUSERSITE=1
export PYTHONPATH="${DEEPEP_OVERLAY}:${SGLANG}/python:${ROOT}"

echo "Kernel-Harness HEAD: ${KH_HEAD}"
printf 'Kernel-Harness pre-run status:\n%s\n' "${KH_STATUS:-<clean>}"
echo "SGLang HEAD: ${SGLANG_HEAD}"
printf 'SGLang pre-run status:\n%s\n' "${SGLANG_STATUS:-<clean>}"

test -f "${DEEPEP_OVERLAY}/deep_ep_cpp.cpython-312-x86_64-linux-gnu.so"
sha256sum "${DEEPEP_OVERLAY}/deep_ep_cpp.cpython-312-x86_64-linux-gnu.so"
.venv/bin/python - <<'PY' | tee "${IMPORT_IDENTITY}"
from pathlib import Path
import deep_ep

print(Path(deep_ep.__file__).resolve())
PY
nvidia-smi \
  --query-gpu=index,uuid,name,clocks.current.sm,clocks.current.memory,pstate \
  --format=csv,noheader | tee "${GPU_IDENTITY}"

for workload in \
  ep4_deepep_normal_dispatch_prefill \
  ep4_deepep_normal_combine_prefill; do
  for repeat_id in 1 2 3; do
    serving_native/run.sh "${workload}" \
      --candidate serving_native/candidates/reference.py \
      --warmup 3 --repeat 10 \
      --output "${EP4_DIR}/${workload}_identity_pair_${repeat_id}.json"
  done
done

.venv/bin/python "${EVIDENCE}/summarize_ep4.py"
