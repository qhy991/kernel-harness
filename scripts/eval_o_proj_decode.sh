#!/usr/bin/env bash
# Tiny helper: run authoritative evaluate for the bridged o_proj task.
set -euo pipefail
HARNESS_ROOT="${KDA_HARNESS_ROOT:-/home/qinhaiyan/Kernel-Harness}"
cd "$HARNESS_ROOT"
exec .venv/bin/python testbench/bin/evaluate.py \
  testbench/tasks/glm52/o_proj_decode "$@"
