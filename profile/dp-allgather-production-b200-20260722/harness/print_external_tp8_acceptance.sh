#!/usr/bin/env bash
set -euo pipefail

# Command manifest only: this script prints but never executes TP8 commands.
# The four-GPU lock wrapper intentionally cannot expose eight GPUs, so these
# commands must run later in an independently reserved eight-B200 environment.
KH_ROOT=/home/qinhaiyan/glm52-goal-runs/23-dp_allgather_production/kernel-harness
SGLANG_ROOT=/home/qinhaiyan/glm52-goal-runs/23-dp_allgather_production/sglang
CAMPAIGN_ROOT="${KH_ROOT}/profile/dp-allgather-production-b200-20260722"

if [[ $# -ne 1 ]]; then
  echo "usage: bash $0 /absolute/path/to/final-candidate.py-or-directory" >&2
  exit 64
fi
candidate="$1"
if [[ "${candidate}" != /* ]]; then
  echo "candidate path must be absolute: ${candidate}" >&2
  exit 64
fi

cat <<EOF
# UNEXECUTED EXTERNAL TP8 COMMAND MANIFEST
# Preconditions: one exclusively reserved node with eight B200 GPUs; the exact
# revisions and package imports recorded in manifest.json; no four-GPU wrapper.
# TP4 evidence must not be copied into these output paths.

export SGLANG_ROOT=${SGLANG_ROOT}
export PYTHONPATH=${SGLANG_ROOT}/python:${KH_ROOT}
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export SGLANG_GLM52_OPT=0
export SGLANG_DP_USE_GATHERV=0
cd ${KH_ROOT}
mkdir -p ${CAMPAIGN_ROOT}/raw/tp8-production-external
EOF

for workload in \
  dp_allgather_decode_m16 \
  dp_allgather_decode_m32 \
  dp_sumlen_gather_prefill \
  dp_allgather_prefill
do
  for replicate in 1 2 3; do
    printf 'serving_native/run.sh %q --warmup 5 --repeat 30 --output %q\n' \
      "${workload}" \
      "${CAMPAIGN_ROOT}/raw/tp8-production-external/${workload}.reference.session${replicate}.json"
    printf 'serving_native/run.sh %q --candidate %q --warmup 5 --repeat 30 --output %q\n' \
      "${workload}" \
      "${candidate}" \
      "${CAMPAIGN_ROOT}/raw/tp8-production-external/${workload}.paired.session${replicate}.json"
  done
done

cat <<'EOF'

# These per-op commands are necessary but insufficient for promotion. Before an
# enable decision, append and execute exact commands for:
#   1. live GLM-5.2 balanced server reachability and graph replay,
#   2. the containing dense-layer/logits region actually observed by that trace,
#   3. the frozen end-to-end request workload for stock and candidate policies.
# The model artifact and client fixture are intentionally not invented here; their
# absence remains an explicit external acceptance blocker in manifest.json.
EOF
