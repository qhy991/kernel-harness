#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
SGLANG_ROOT="$(cd "${ROOT}/../sglang" && pwd)"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${KERNEL_HARNESS_PYTHON:-${ROOT}/.venv/bin/python}"
OUT="${1:?usage: run_default_off_gpu_control.sh OUTPUT_JSON CPU_CONTROL_JSON}"
CPU_CONTROL="${2:?usage: run_default_off_gpu_control.sh OUTPUT_JSON CPU_CONTROL_JSON}"
EXPECTED_CACHE="/home/qinhaiyan/glm52-v2-goal-runs/cache/27-attn_o_decode_direct_nk"

available_kb="$(df -Pk / | awk 'NR == 2 {print $4}')"
if (( available_kb < 8 * 1024 * 1024 )); then
  echo "resource gate: root free space is below 8 GiB" >&2
  exit 76
fi
df -h /

for variable in SGLANG_DG_CACHE_DIR DG_JIT_CACHE_DIR TRITON_CACHE_DIR TORCH_EXTENSIONS_DIR; do
  value="${!variable:-}"
  case "${value}" in
    "${EXPECTED_CACHE}"/*) ;;
    *)
      echo "${variable} is outside the task-local cache: ${value}" >&2
      exit 3
      ;;
  esac
done

if [[ -n "$(git -C "${ROOT}" status --porcelain)" ]]; then
  echo "kernel-harness must be clean before audited default-off control" >&2
  exit 3
fi
if [[ -n "$(git -C "${SGLANG_ROOT}" status --porcelain)" ]]; then
  echo "sglang must be clean before audited default-off control" >&2
  exit 3
fi
if ! git -C "${ROOT}" merge-base --is-ancestor \
  c1c48c3d1e826c243727ed45d52ef8dbfeb3f701 HEAD; then
  echo "exact task00 V2 commit is not an ancestor" >&2
  exit 3
fi

export PYTHONPATH="${SGLANG_ROOT}/python:${ROOT}:${PYTHONPATH:-}"
export SGLANG_ENABLE_JIT_DEEPGEMM=1
export SGLANG_JIT_DEEPGEMM_PRECOMPILE=0
export SGLANG_GLM52_OPT=0
export SGLANG_OPT_GLM52_ATTN_O_DECODE_DIRECT_NK=0
export SGLANG_GLM52_ENV_FILE="${HERE}/empty_glm52.env"

"${PY}" "${HERE}/audit_default_off_control.py" "${CPU_CONTROL}"
"${PY}" "${HERE}/default_off_control.py" \
  --mode gpu \
  --output "${OUT}" \
  --cpu-control "${CPU_CONTROL}" \
  --kernel-harness-root "${ROOT}" \
  --sglang-root "${SGLANG_ROOT}"
"${PY}" "${HERE}/audit_default_off_control.py" "${OUT}"
