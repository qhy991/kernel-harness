#!/usr/bin/env bash
set -euo pipefail

# Command manifest only: this script prints but never executes TP8 commands.
# The four-GPU lock wrapper intentionally cannot expose eight GPUs, so these
# commands must run later in an independently reserved eight-B200 environment.
KH_ROOT=/home/qinhaiyan/glm52-goal-runs/23-dp_allgather_production/kernel-harness
SGLANG_ROOT=/home/qinhaiyan/glm52-goal-runs/23-dp_allgather_production/sglang
CAMPAIGN_ROOT="${KH_ROOT}/profile/dp-allgather-production-b200-20260722"

if [[ $# -ne 2 ]]; then
  echo "usage: bash $0 /absolute/path/to/final-candidate.py-or-directory UNIQUE_SESSION" >&2
  exit 64
fi
candidate="$1"
session="$2"
if [[ "${candidate}" != /* ]]; then
  echo "candidate path must be absolute: ${candidate}" >&2
  exit 64
fi
if [[ ! -f "${candidate}" && ! -d "${candidate}" ]]; then
  echo "candidate not found: ${candidate}" >&2
  exit 66
fi
candidate="$(realpath -e "${candidate}")"
[[ "${session}" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "unsafe session: ${session}" >&2; exit 64; }
[[ "${session}" != "." && "${session}" != ".." ]] || { echo "unsafe session: ${session}" >&2; exit 64; }
run_root="${CAMPAIGN_ROOT}/raw/tp8-production-external/${session}"

cat <<EOF
# UNEXECUTED EXTERNAL TP8 COMMAND MANIFEST
# Preconditions: one exclusively reserved node with eight B200 GPUs; the exact
# revisions and package imports recorded in manifest.json; no four-GPU wrapper.
# TP4 evidence must not be copied into these output paths.

set -euo pipefail
export SGLANG_ROOT=${SGLANG_ROOT}
export KERNEL_HARNESS_PYTHON=${KH_ROOT}/.venv/bin/python
export PYTHONPATH=${SGLANG_ROOT}/python:${KH_ROOT}
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export SGLANG_GLM52_OPT=0
export SGLANG_DP_USE_GATHERV=0
export NCCL_CUMEM_ENABLE=0
export NCCL_NVLS_ENABLE=0
export CUDA_DEVICE_MAX_CONNECTIONS=8
export CUDA_MODULE_LOADING=AUTO
unset NCCL_ALGO NCCL_PROTO SGLANG_NCCL_SO_PATH NCCL_DEBUG NCCL_DEBUG_SUBSYS NCCL_DEBUG_FILE NCCL_GRAPH_MIXING_SUPPORT
cd ${KH_ROOT}
kernel_harness_status_before="\$(git status --short)"
sglang_status_before="\$(git -C ${SGLANG_ROOT} status --short)"
test ! -e ${run_root}
mkdir -p ${run_root}
env | sort > ${run_root}/environment.txt
git rev-parse HEAD > ${run_root}/kernel-harness.sha
printf '%s\n' "\${kernel_harness_status_before}" > ${run_root}/kernel-harness.git-status.txt
git -C ${SGLANG_ROOT} rev-parse HEAD > ${run_root}/sglang.sha
printf '%s\n' "\${sglang_status_before}" > ${run_root}/sglang.git-status.txt
export SERVING_NATIVE_KH_STATUS_BEFORE_FILE=${run_root}/kernel-harness.git-status.txt
export SERVING_NATIVE_SGLANG_STATUS_BEFORE_FILE=${run_root}/sglang.git-status.txt
record_incomplete_run() {
  status=\$?
  if [[ \${status} -ne 0 ]]; then
    printf 'status=INCOMPLETE_INVALID_FOR_PERFORMANCE_CLAIMS\nexit_code=%s\n' "\${status}" \
      > ${run_root}/INCOMPLETE.txt
  fi
}
trap record_incomplete_run EXIT
nvidia-smi topo -m > ${run_root}/topology.txt
nvidia-smi --query-gpu=index,uuid,name,pci.bus_id,driver_version,clocks.current.sm,clocks.current.memory,pstate --format=csv > ${run_root}/gpu-snapshot.csv
export SERVING_NATIVE_TOPOLOGY_FILE=${run_root}/topology.txt
export SERVING_NATIVE_GPU_SNAPSHOT_FILE=${run_root}/gpu-snapshot.csv
${KH_ROOT}/.venv/bin/python testbench/bin/check_env.py > ${run_root}/check-env.txt 2>&1
EOF

for workload in \
  dp_allgather_decode_m16 \
  dp_allgather_decode_m32 \
  dp_allgather_prefill
do
  for replicate in 1 2 3; do
    printf 'serving_native/run.sh %q --warmup 5 --repeat 30 --output %q 2>&1 | tee %q\n' \
      "${workload}" \
      "${run_root}/${workload}.reference.session${replicate}.json" \
      "${run_root}/${workload}.reference.session${replicate}.log"
    printf 'serving_native/run.sh %q --candidate %q --warmup 5 --repeat 30 --output %q 2>&1 | tee %q\n' \
      "${workload}" \
      "${candidate}" \
      "${run_root}/${workload}.paired.session${replicate}.json" \
      "${run_root}/${workload}.paired.session${replicate}.log"
  done
done

for replicate in 1 2 3; do
  printf 'serving_native/run.sh dp_sumlen_gather_prefill --warmup 5 --repeat 30 --output %q 2>&1 | tee %q\n' \
    "${run_root}/dp_sumlen_gather_prefill.reference.session${replicate}.json" \
    "${run_root}/dp_sumlen_gather_prefill.reference.session${replicate}.log"
done

cat <<EOF
trap - EXIT
printf 'status=COMPLETE\ncompleted_utc=%s\n' "\$(date -u +%Y-%m-%dT%H:%M:%SZ)" > ${run_root}/COMPLETE.txt
EOF

cat <<'EOF'

# These per-op commands are necessary but insufficient for promotion. Before an
# enable decision, append and execute exact commands for:
#   1. live GLM-5.2 balanced server reachability and graph replay,
#   2. the containing dense-layer/logits region actually observed by that trace,
#   3. the frozen end-to-end request workload for stock and candidate policies.
# The model artifact and client fixture are intentionally not invented here; their
# absence remains an explicit external acceptance blocker in manifest.json.
EOF
