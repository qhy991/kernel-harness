#!/usr/bin/env bash
set -euo pipefail

# CPU-only structural validation. This script must never launch torchrun or import
# CUDA through an ad-hoc probe; GPU/runtime evidence belongs in the locked scripts.
KH_ROOT=/home/qinhaiyan/glm52-goal-runs/23-dp_allgather_production/kernel-harness
SGLANG_ROOT=/home/qinhaiyan/glm52-goal-runs/23-dp_allgather_production/sglang

cd "${KH_ROOT}"
export SGLANG_ROOT
export PYTHONPATH="${SGLANG_ROOT}/python:${KH_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

echo "Kernel-Harness revision: $(git rev-parse HEAD)"
git status --short
echo "SGLang revision: $(git -C "${SGLANG_ROOT}" rev-parse HEAD)"
git -C "${SGLANG_ROOT}" status --short

"${KH_ROOT}/.venv/bin/python" serving_native/selftest.py
serving_native/run.sh --list

for workload in \
  dp_allgather_decode_m16 \
  dp_allgather_decode_m32 \
  dp_sumlen_gather_prefill \
  dp_allgather_prefill \
  tp4_allgather_decode_m16 \
  tp4_allgather_decode_m32 \
  tp4_dp_sumlen_gather_prefill \
  tp4_allgather_prefill
do
  serving_native/run.sh --describe "${workload}"
done

python3 testbench/bin/selftest.py
python3 testbench/bin/verify_harness.py
"${KH_ROOT}/.venv/bin/python" -m unittest discover -s serving_native/tests -v
