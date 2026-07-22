#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${KERNEL_HARNESS_PYTHON:-${ROOT}/.venv/bin/python}"

if [[ ! -x "${PY}" ]]; then
  echo "Python environment not found: ${PY}" >&2
  exit 3
fi

DEFAULT_SGLANG_ROOT="$(cd "${ROOT}/../sglang" 2>/dev/null && pwd || true)"
export SGLANG_ROOT="${SGLANG_ROOT:-${DEFAULT_SGLANG_ROOT}}"
if [[ ! -d "${SGLANG_ROOT}/python/sglang" ]]; then
  echo "SGLang source tree not found: ${SGLANG_ROOT}; set SGLANG_ROOT explicitly" >&2
  exit 3
fi
export PYTHONPATH="${SGLANG_ROOT}/python:${ROOT}:${PYTHONPATH:-}"

if [[ $# -eq 0 ]]; then
  exec "${PY}" "${ROOT}/serving_native/runner.py" --list
fi

if [[ "$1" == "--list" ]]; then
  exec "${PY}" "${ROOT}/serving_native/runner.py" --list
fi

if [[ "$1" == "--describe" ]]; then
  [[ $# -eq 2 ]] || { echo "usage: run.sh --describe TASK" >&2; exit 3; }
  exec "${PY}" "${ROOT}/serving_native/runner.py" --describe "$2"
fi

TASK="$1"
shift
exec "${PY}" "${ROOT}/serving_native/launch.py" "${TASK}" "$@"
