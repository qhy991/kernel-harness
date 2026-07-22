#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT=/home/qinhaiyan/glm52-goal-runs/03-dsa_prefill_attention/kernel-harness
SGLANG_ROOT=/home/qinhaiyan/glm52-goal-runs/03-dsa_prefill_attention/sglang
RUN_DIR="$REPO_ROOT/profile/dsa-prefill-trtllm-m4096-pdl-off-20260722"

export CUDA_VISIBLE_DEVICES=3
export SGLANG_ROOT
export PYTHONPATH="$SGLANG_ROOT/python:$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

exec "$REPO_ROOT/.venv/bin/python" \
  "$RUN_DIR/harness/profile_dsa_prefill.py" "$@"
