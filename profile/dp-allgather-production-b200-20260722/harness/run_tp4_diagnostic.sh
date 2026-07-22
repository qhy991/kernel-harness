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
  "8:/home/qinhaiyan/glm52-goal-runs/locks/all4.intent.lock" \
  "9:/home/qinhaiyan/glm52-goal-runs/locks/gpu0.lock" \
  "10:/home/qinhaiyan/glm52-goal-runs/locks/gpu1.lock" \
  "11:/home/qinhaiyan/glm52-goal-runs/locks/gpu2.lock" \
  "12:/home/qinhaiyan/glm52-goal-runs/locks/gpu3.lock"
do
  fd="${fd_and_path%%:*}"
  expected="${fd_and_path#*:}"
  actual="$(readlink -f "/proc/$$/fd/${fd}" 2>/dev/null || true)"
  [[ "${actual}" == "${expected}" ]] || under_lock=false
  flock -n "${fd}" 2>/dev/null || under_lock=false
done
if [[ "${under_lock}" != true ]]; then
  exec "${LOCK}" bash "$0" "$@"
fi
[[ "${CUDA_VISIBLE_DEVICES:-}" == "0,1,2,3" ]] || {
  echo "four-GPU wrapper did not expose the required physical GPU set" >&2
  exit 75
}

assert_no_external_cuda() {
  if nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null \
      | grep -q '[0-9]'; then
    echo "foreign CUDA process appeared while the four-GPU lock was held" >&2
    exit 75
  fi
}

candidate=""
warmup=5
repeat=30
replicates=3
session="$(date -u +%Y%m%dT%H%M%SZ)"
nccl_algo=auto
nccl_proto=auto
selected_workload=""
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
    --replicates)
      [[ $# -ge 2 ]] || { echo "--replicates requires an integer" >&2; exit 64; }
      replicates="$2"
      shift 2
      ;;
    --session)
      [[ $# -ge 2 ]] || { echo "--session requires a label" >&2; exit 64; }
      session="$2"
      shift 2
      ;;
    --nccl-algo)
      [[ $# -ge 2 ]] || { echo "--nccl-algo requires a value" >&2; exit 64; }
      nccl_algo="$2"
      shift 2
      ;;
    --nccl-proto)
      [[ $# -ge 2 ]] || { echo "--nccl-proto requires a value" >&2; exit 64; }
      nccl_proto="$2"
      shift 2
      ;;
    --workload)
      [[ $# -ge 2 ]] || { echo "--workload requires a name" >&2; exit 64; }
      selected_workload="$2"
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
[[ "${replicates}" =~ ^[1-3]$ ]] || { echo "invalid --replicates (expected 1-3): ${replicates}" >&2; exit 64; }
[[ "${session}" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "unsafe --session label: ${session}" >&2; exit 64; }
[[ "${session}" != "." && "${session}" != ".." ]] || { echo "unsafe --session label: ${session}" >&2; exit 64; }
[[ "${nccl_algo}" =~ ^(auto|Ring|Tree|NVLS|NVLSTree|CollnetDirect|CollnetChain|PAT)$ ]] || { echo "invalid --nccl-algo: ${nccl_algo}" >&2; exit 64; }
[[ "${nccl_proto}" =~ ^(auto|Simple|LL|LL128)$ ]] || { echo "invalid --nccl-proto: ${nccl_proto}" >&2; exit 64; }
case "${selected_workload}" in
  ""|tp4_allgather_decode_m16|tp4_allgather_decode_m32|tp4_dp_sumlen_gather_prefill|tp4_allgather_prefill) ;;
  *) echo "invalid --workload: ${selected_workload}" >&2; exit 64 ;;
esac
if [[ -n "${candidate}" && ! -f "${candidate}" && ! -d "${candidate}" ]]; then
  echo "candidate not found: ${candidate}" >&2
  exit 66
fi
if [[ -n "${candidate}" ]]; then
  candidate="$(realpath -e "${candidate}")"
fi

cd "${KH_ROOT}"
export SGLANG_ROOT
export KERNEL_HARNESS_PYTHON="${KH_ROOT}/.venv/bin/python"
export PYTHONPATH="${SGLANG_ROOT}/python:${KH_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export SGLANG_GLM52_OPT=0
export SGLANG_DP_USE_GATHERV=0
export NCCL_CUMEM_ENABLE=0
export NCCL_NVLS_ENABLE=0
export CUDA_DEVICE_MAX_CONNECTIONS=8
export CUDA_MODULE_LOADING=AUTO
unset NCCL_ALGO NCCL_PROTO SGLANG_NCCL_SO_PATH NCCL_DEBUG NCCL_DEBUG_SUBSYS NCCL_DEBUG_FILE NCCL_GRAPH_MIXING_SUPPORT
if [[ "${nccl_algo}" != auto ]]; then export NCCL_ALGO="${nccl_algo}"; fi
if [[ "${nccl_proto}" != auto ]]; then export NCCL_PROTO="${nccl_proto}"; fi

kernel_harness_status_before="$(git status --short)"
sglang_status_before="$(git -C "${SGLANG_ROOT}" status --short)"
run_root="${CAMPAIGN_ROOT}/raw/tp4-diagnostic/${session}"
[[ ! -e "${run_root}" ]] || { echo "refusing existing run directory: ${run_root}" >&2; exit 73; }
mkdir -p "${run_root}"

record_incomplete_run() {
  status=$?
  if [[ ${status} -ne 0 ]]; then
    {
      echo "status=INCOMPLETE_INVALID_FOR_PERFORMANCE_CLAIMS"
      echo "exit_code=${status}"
      echo "detected_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
      echo "reason=the locked diagnostic bundle exited before every requested session completed"
      echo "compute_processes_at_exit:"
      nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory \
        --format=csv,noheader,nounits 2>&1 || true
    } > "${run_root}/INCOMPLETE.txt"
  fi
}
trap record_incomplete_run EXIT

{
  echo "lane=diagnostic_tp4_not_production_tp8"
  echo "kernel_harness_sha=$(git rev-parse HEAD)"
  echo "sglang_sha=$(git -C "${SGLANG_ROOT}" rev-parse HEAD)"
  echo "cuda_visible_devices=${CUDA_VISIBLE_DEVICES:-UNSET}"
  echo "candidate=${candidate:-NONE_REFERENCE_ONLY}"
  echo "warmup=${warmup}"
  echo "repeat=${repeat}"
  echo "replicates=${replicates}"
  echo "nccl_algo=${nccl_algo}"
  echo "nccl_proto=${nccl_proto}"
  echo "selected_workload=${selected_workload:-ALL}"
} > "${run_root}/session.env"
printf '%s\n' "${kernel_harness_status_before}" > "${run_root}/kernel-harness.git-status.txt"
printf '%s\n' "${sglang_status_before}" > "${run_root}/sglang.git-status.txt"
export SERVING_NATIVE_KH_STATUS_BEFORE_FILE="${run_root}/kernel-harness.git-status.txt"
export SERVING_NATIVE_SGLANG_STATUS_BEFORE_FILE="${run_root}/sglang.git-status.txt"
nvidia-smi --query-gpu=index,uuid,name,pci.bus_id,driver_version,clocks.current.sm,clocks.current.memory,pstate --format=csv \
  > "${run_root}/gpu-snapshot.csv"
nvidia-smi topo -m > "${run_root}/topology.txt"
export SERVING_NATIVE_GPU_SNAPSHOT_FILE="${run_root}/gpu-snapshot.csv"
export SERVING_NATIVE_TOPOLOGY_FILE="${run_root}/topology.txt"
"${KH_ROOT}/.venv/bin/python" testbench/bin/check_env.py \
  > "${run_root}/check-env.txt" 2>&1
assert_no_external_cuda

# Three separate harness initializations are retained as separate sessions per
# bucket. The runner records rank-max latency; its raw JSON must also retain the
# per-rank samples before any campaign claim is made.
workloads=(
  tp4_allgather_decode_m16
  tp4_allgather_decode_m32
  tp4_dp_sumlen_gather_prefill
  tp4_allgather_prefill
)
if [[ -n "${selected_workload}" ]]; then
  workloads=("${selected_workload}")
fi
for workload in "${workloads[@]}"; do
  candidate_args=()
  label=reference
  if [[ -n "${candidate}" && "${workload}" != tp4_dp_sumlen_gather_prefill ]]; then
    candidate_args=(--candidate "${candidate}")
    label=paired
  fi
  for ((replicate = 1; replicate <= replicates; replicate++)); do
    assert_no_external_cuda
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
assert_no_external_cuda

trap - EXIT
{
  echo "status=COMPLETE"
  echo "completed_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
} > "${run_root}/COMPLETE.txt"

echo "TP4 diagnostic artifacts: ${run_root}"
echo "These artifacts cannot satisfy or be relabeled as TP8 production acceptance."
