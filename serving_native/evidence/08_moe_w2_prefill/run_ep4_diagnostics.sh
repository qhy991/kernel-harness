#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/qinhaiyan/glm52-goal-runs/08-moe_w2_prefill/kernel-harness
SGLANG=/home/qinhaiyan/glm52-goal-runs/08-moe_w2_prefill/sglang
DEEPEP_OVERLAY=${SGLANG}/build/deepep-overlay-goal08
EVIDENCE=${ROOT}/serving_native/evidence/08_moe_w2_prefill
CAPTURE_ROOT=${EP4_EVIDENCE:-${EVIDENCE}}
EP4_DIR=${CAPTURE_ROOT}/ep4
EP4_LOG=${CAPTURE_ROOT}/ep4_campaign.log
IMPORT_IDENTITY=${CAPTURE_ROOT}/ep4_deepep_import_identity.txt
GPU_IDENTITY=${CAPTURE_ROOT}/ep4_gpu_identity.txt

if [[ "${CUDA_VISIBLE_DEVICES:-}" != "0,1,2,3" ]]; then
  echo "invoke this script through with_all_gpus_lock.sh" >&2
  exit 64
fi
KH_HEAD=$(git -C "${ROOT}" rev-parse HEAD)
KH_STATUS=$(git -C "${ROOT}" status --short)
SGLANG_HEAD=$(git -C "${SGLANG}" rev-parse HEAD)
SGLANG_STATUS=$(git -C "${SGLANG}" status --short)
for path in "${EP4_LOG}" "${IMPORT_IDENTITY}" "${GPU_IDENTITY}" "${EP4_DIR}"; do
  if [[ -e "${path}" || -L "${path}" ]]; then
    echo "refusing to overwrite EP4 evidence: ${path}" >&2
    exit 64
  fi
done
mkdir -p "${CAPTURE_ROOT}"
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

# This is this goal's isolated install of SGLang's pinned stock DeepEP wheel.
# Its exact source/build provenance and hashes are recorded in
# source_build_record.md. It is never used as an EP8 or candidate artifact.
test -f "${DEEPEP_OVERLAY}/deep_ep_cpp.cpython-312-x86_64-linux-gnu.so"
sha256sum "${DEEPEP_OVERLAY}/deep_ep_cpp.cpython-312-x86_64-linux-gnu.so"
.venv/bin/python - <<'PY' | tee "${IMPORT_IDENTITY}"
from pathlib import Path
import deep_ep

print(Path(deep_ep.__file__).resolve())
PY

nvidia-smi --query-gpu=index,uuid,name,clocks.current.sm,clocks.current.memory,pstate \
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

.venv/bin/python "${EVIDENCE}/summarize_ep4.py" \
  --evidence-dir "${CAPTURE_ROOT}"
