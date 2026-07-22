#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${KERNEL_HARNESS_PYTHON:-${ROOT}/.venv/bin/python}"

if [[ ! -x "${PY}" ]]; then
  echo "Python environment not found: ${PY}" >&2
  exit 3
fi

ISOLATED_SGLANG_ROOT="$(dirname "${ROOT}")/sglang"
DEFAULT_SGLANG_ROOT="/home/qinhaiyan/sglang"
if [[ -d "${ISOLATED_SGLANG_ROOT}/python/sglang" ]]; then
  DEFAULT_SGLANG_ROOT="${ISOLATED_SGLANG_ROOT}"
fi
export SGLANG_ROOT="${SGLANG_ROOT:-${DEFAULT_SGLANG_ROOT}}"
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
