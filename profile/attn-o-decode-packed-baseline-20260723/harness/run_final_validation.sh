#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
RUN_DIR="${ROOT}/profile/attn-o-decode-packed-baseline-20260723"
OUT="${RUN_DIR}/analysis/final_gpu_validation.txt"

exec > >(tee "${OUT}") 2>&1

date -u +%FT%TZ
printf 'CUDA_VISIBLE_DEVICES=%s\n' "${CUDA_VISIBLE_DEVICES:-<unset>}"
git -C "${ROOT}" rev-parse HEAD
git -C "${ROOT}" status --short

"${ROOT}/.venv/bin/python" "${ROOT}/testbench/bin/check_env.py"
python3 "${ROOT}/testbench/bin/verify_harness.py"

date -u +%FT%TZ
