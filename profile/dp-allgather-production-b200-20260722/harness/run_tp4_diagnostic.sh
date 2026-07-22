#!/usr/bin/env bash
set -euo pipefail

# Runs both decode AllGather buckets, the live SUM_LEN prefill bridge, and the
# MAX_LEN prefill alternate while holding the four-GPU scheduler lock.
LOCK=/home/qinhaiyan/glm52-goal-runs/with_all_gpus_lock.sh
KH_ROOT=/home/qinhaiyan/glm52-goal-runs/23-dp_allgather_production/kernel-harness
SGLANG_ROOT=/home/qinhaiyan/glm52-goal-runs/23-dp_allgather_production/sglang
CAMPAIGN_ROOT="${KH_ROOT}/profile/dp-allgather-production-b200-20260722"

under_lock=true
for fd_and_path in \
  "9:/home/qinhaiyan/glm52-goal-runs/locks/gpu0.lock" \
  "10:/home/qinhaiyan/glm52-goal-runs/locks/gpu1.lock" \
  "11:/home/qinhaiyan/glm52-goal-runs/locks/gpu2.lock" \
  "12:/home/qinhaiyan/glm52-goal-runs/locks/gpu3.lock"
do
  fd="${fd_and_path%%:*}"
  expected="${fd_and_path#*:}"
  actual="$(readlink -f "/proc/$$/fd/${fd}" 2>/dev/null || true)"
  [[ "${actual}" == "${expected}" ]] || under_lock=false
done
if [[ "${under_lock}" != true ]]; then
  exec "${LOCK}" bash "$0" "$@"
fi
[[ "${CUDA_VISIBLE_DEVICES:-}" == "0,1,2,3" ]] || {
  echo "four-GPU wrapper did not expose the required physical GPU set" >&2
  exit 75
}

candidate=""
warmup=5
repeat=30
session="$(date -u +%Y%m%dT%H%M%SZ)"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --candidate)
      [[ $# -ge 2 ]] || { echo "--candidate requires a path" >&2; exit 64; }
      candidate="$2"
      shift 2
      ;;
    --warmup)
      [[ $# -ge 2 ]] || { echo "--warmup requires an integer" >&2; exit 64; }
      warmup="$2"
      shift 2
      ;;
    --repeat)
      [[ $# -ge 2 ]] || { echo "--repeat requires an integer" >&2; exit 64; }
      repeat="$2"
      shift 2
      ;;
    --session)
      [[ $# -ge 2 ]] || { echo "--session requires a label" >&2; exit 64; }
      session="$2"
      shift 2
      ;;
    *)
      echo "unknown argument: $1" >&2
      exit 64
      ;;
  esac
done

[[ "${warmup}" =~ ^[0-9]+$ ]] || { echo "invalid --warmup: ${warmup}" >&2; exit 64; }
[[ "${repeat}" =~ ^[1-9][0-9]*$ ]] || { echo "invalid --repeat: ${repeat}" >&2; exit 64; }
[[ "${session}" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "unsafe --session label: ${session}" >&2; exit 64; }
if [[ -n "${candidate}" && ! -f "${candidate}" && ! -d "${candidate}" ]]; then
  echo "candidate not found: ${candidate}" >&2
  exit 66
fi
if [[ -n "${candidate}" ]]; then
  candidate="$(realpath -e "${candidate}")"
fi

cd "${KH_ROOT}"
export SGLANG_ROOT
export PYTHONPATH="${SGLANG_ROOT}/python:${KH_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export SGLANG_GLM52_OPT=0
export SGLANG_DP_USE_GATHERV=0

run_root="${CAMPAIGN_ROOT}/raw/tp4-diagnostic/${session}"
mkdir -p "${run_root}"

{
  echo "lane=diagnostic_tp4_not_production_tp8"
  echo "kernel_harness_sha=$(git rev-parse HEAD)"
  echo "sglang_sha=$(git -C "${SGLANG_ROOT}" rev-parse HEAD)"
  echo "cuda_visible_devices=${CUDA_VISIBLE_DEVICES:-UNSET}"
  echo "candidate=${candidate:-NONE_REFERENCE_ONLY}"
  echo "warmup=${warmup}"
  echo "repeat=${repeat}"
} > "${run_root}/session.env"
git status --short > "${run_root}/kernel-harness.git-status.txt"
git -C "${SGLANG_ROOT}" status --short > "${run_root}/sglang.git-status.txt"
nvidia-smi --query-gpu=index,uuid,name,pci.bus_id,driver_version,clocks.current.sm,clocks.current.memory,pstate --format=csv \
  > "${run_root}/gpu-snapshot.csv"
nvidia-smi topo -m > "${run_root}/topology.txt"
"${KH_ROOT}/.venv/bin/python" testbench/bin/check_env.py \
  > "${run_root}/check-env.txt" 2>&1

candidate_args=()
label=reference
if [[ -n "${candidate}" ]]; then
  candidate_args=(--candidate "${candidate}")
  label=paired
fi

# Three separate harness initializations are retained as separate sessions per
# bucket. The runner records rank-max latency; its raw JSON must also retain the
# per-rank samples before any campaign claim is made.
for workload in \
  tp4_allgather_decode_m16 \
  tp4_allgather_decode_m32 \
  tp4_dp_sumlen_gather_prefill \
  tp4_allgather_prefill
do
  for replicate in 1 2 3; do
    result="${run_root}/${workload}.${label}.session${replicate}.json"
    log="${run_root}/${workload}.${label}.session${replicate}.log"
    echo "Running ${workload} session ${replicate}; TP4 diagnostic only" | tee "${log}"
    timeout --signal=TERM --kill-after=30s 300s \
      serving_native/run.sh "${workload}" \
        --warmup "${warmup}" \
        --repeat "${repeat}" \
        --output "${result}" \
        "${candidate_args[@]}" 2>&1 | tee -a "${log}"
  done
done

echo "TP4 diagnostic artifacts: ${run_root}"
echo "These artifacts cannot satisfy or be relabeled as TP8 production acceptance."
