#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PY="${KERNEL_HARNESS_PYTHON:-${ROOT}/.venv/bin/python}"
RUN_LABEL="${1:?usage: finalize_existing_run.sh RUN_LABEL}"
OUT="${ROOT}/profile/dsa_flashmla_kv_scheduler_campaign_20260722/runs/${RUN_LABEL}"

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" || "${CUDA_VISIBLE_DEVICES}" == *,* ]]; then
  echo "run this finalizer through with_flexible_gpu.sh" >&2
  exit 64
fi
if [[ ! -d "${OUT}" || -e "${OUT}/campaign.complete" ]]; then
  echo "run is missing or already finalized: ${OUT}" >&2
  exit 3
fi
if [[ "$(find "${OUT}/reports" -maxdepth 1 -name '*.ncu-rep' | wc -l)" -ne 8 ]]; then
  echo "expected all eight immutable NCU reports before finalizing" >&2
  exit 3
fi

export SGLANG_ROOT="${SGLANG_ROOT:-$(dirname "${ROOT}")/sglang}"
export PYTHONPATH="${SGLANG_ROOT}/python:${ROOT}:${PYTHONPATH:-}"
extension_path="$(${PY} - <<'PY'
from pathlib import Path
import sgl_kernel
import sgl_kernel.flash_mla
print(Path(sgl_kernel.flashmla_ops.__file__).resolve())
PY
)"
cuobjdump --dump-resource-usage "${extension_path}" \
  >"${OUT}/analysis/flashmla_resource_usage.txt" 2>&1
sha256sum "${extension_path}" >"${OUT}/analysis/flashmla_extension.sha256"
{
  date -u --iso-8601=seconds
  echo "finalizer_gpu_visibility=${CUDA_VISIBLE_DEVICES}"
  echo "note=measurement and profiler commands completed in the original locked run; this wrapper only finalized CPU binary inspection"
} >"${OUT}/campaign.complete"
echo "campaign finalized: ${OUT}"
