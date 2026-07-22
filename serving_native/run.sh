#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${KERNEL_HARNESS_PYTHON:-${ROOT}/.venv/bin/python}"

if [[ ! -x "${PY}" ]]; then
  echo "Python environment not found: ${PY}" >&2
  exit 3
fi

SIBLING_SGLANG="$(cd "${ROOT}/.." && pwd)/sglang"
if [[ -z "${SGLANG_ROOT:-}" && -d "${SIBLING_SGLANG}/python/sglang" ]]; then
  export SGLANG_ROOT="${SIBLING_SGLANG}"
else
  export SGLANG_ROOT="${SGLANG_ROOT:-/home/qinhaiyan/sglang}"
fi
if [[ ! -d "${SGLANG_ROOT}/python/sglang" ]]; then
  echo "Invalid SGLANG_ROOT (missing python/sglang): ${SGLANG_ROOT}" >&2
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
