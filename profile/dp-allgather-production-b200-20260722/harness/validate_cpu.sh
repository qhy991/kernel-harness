#!/usr/bin/env bash
set -euo pipefail

# CPU-only structural validation. This script must never launch torchrun or import
# CUDA through an ad-hoc probe; GPU/runtime evidence belongs in the locked scripts.
KH_ROOT=/home/qinhaiyan/glm52-goal-runs/23-dp_allgather_production/kernel-harness
SGLANG_ROOT=/home/qinhaiyan/glm52-goal-runs/23-dp_allgather_production/sglang

cd "${KH_ROOT}"
export SGLANG_ROOT
export KERNEL_HARNESS_PYTHON="${KH_ROOT}/.venv/bin/python"
export PYTHONPATH="${SGLANG_ROOT}/python:${KH_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export CUDA_VISIBLE_DEVICES=""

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

serving_native/run.sh tp4_allgather_decode_m16 --dry-run --warmup 1 --repeat 1
serving_native/run.sh --dry-run tp4_allgather_decode_m16 --warmup 1 --repeat 1
python3 -m py_compile \
  serving_native/runner.py \
  serving_native/launch.py \
  serving_native/workloads.py \
  serving_native/candidates/allgather_torch.py \
  serving_native/candidates/allgather_pynccl_native.py \
  serving_native/candidates/allgather_grouped_broadcast.py \
  serving_native/tests/test_allgather_candidates.py \
  profile/dp-allgather-production-b200-20260722/analysis/summarize.py
bash -n serving_native/run.sh profile/dp-allgather-production-b200-20260722/harness/*.sh
python3 -m json.tool profile/dp-allgather-production-b200-20260722/manifest.json >/dev/null
"${KH_ROOT}/.venv/bin/python" -m unittest discover -s serving_native/tests -v
python3 testbench/bin/selftest.py
git diff --check

# This repository-wide verifier asks the configured venv to render CUDA tensor
# tables. On a CPU-only invocation it may report the untouched generated mirrors
# stale; preserve the failure as advisory and rerun it inside the GPU lock.
set +e
python3 testbench/bin/verify_harness.py
verify_rc=$?
set -e
if [[ "${verify_rc}" -ne 0 ]]; then
  echo "CPU-only verify_harness advisory exit=${verify_rc}; locked rerun required"
fi
