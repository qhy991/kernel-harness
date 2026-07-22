#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/qinhaiyan/glm52-goal-runs/02-dsa_decode_attention/kernel-harness"
SGLANG_ROOT="/home/qinhaiyan/glm52-goal-runs/02-dsa_decode_attention/sglang"
RUN_LABEL="${1:-memcheck_$(date -u +%Y%m%dT%H%M%SZ)}"
RUN_DIR="$ROOT/profile/dsa_flashmla_kv_bank_conflict_20260722/runs/$RUN_LABEL"

if [[ -e "$RUN_DIR" ]]; then
  echo "refusing to overwrite immutable diagnostic output: $RUN_DIR" >&2
  exit 3
fi
mkdir -p "$RUN_DIR"
cd "$ROOT"

env \
  CUDA_LAUNCH_BLOCKING=1 \
  SGLANG_ROOT="$SGLANG_ROOT" \
  PYTHONPATH="$SGLANG_ROOT/python" \
  compute-sanitizer \
    --tool memcheck \
    --print-limit 20 \
    --log-file "$RUN_DIR/compute-sanitizer.log" \
    .venv/bin/python serving_native/runner.py \
      --task dsa_flashmla_kv_decode_m16 \
      --candidate serving_native/candidates/dsa_flashmla_kv_bank_layout.py \
      --warmup 0 \
      --repeat 1 \
      --output "$RUN_DIR/result.json" \
    >"$RUN_DIR/application.stdout.txt" \
    2>"$RUN_DIR/application.stderr.txt"
