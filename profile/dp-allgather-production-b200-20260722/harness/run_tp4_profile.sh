#!/usr/bin/env bash
set -euo pipefail

# Nsight Systems + NCCL/NVLink evidence for one TP4 diagnostic workload. This
# script deliberately does not invoke Nsight Compute: add NCU only when the
# proposed change contains device code and document the kernel selection.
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

if [[ $# -lt 1 ]]; then
  echo "usage: bash $0 WORKLOAD [CANDIDATE] [--warmup N] [--repeat N] [--nccl-algo VALUE] [--nccl-proto VALUE]" >&2
  exit 64
fi
workload="$1"
shift
candidate=""
nccl_algo=auto
nccl_proto=auto
warmup=3
repeat=10
if [[ $# -gt 0 && "$1" != --* ]]; then
  candidate="$1"
  shift
fi
while [[ $# -gt 0 ]]; do
  case "$1" in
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
    *)
      echo "unknown argument: $1" >&2
      exit 64
      ;;
  esac
done
[[ "${warmup}" =~ ^[0-9]+$ ]] || { echo "invalid --warmup: ${warmup}" >&2; exit 64; }
[[ "${repeat}" =~ ^[1-9][0-9]*$ ]] || { echo "invalid --repeat: ${repeat}" >&2; exit 64; }
[[ "${nccl_algo}" =~ ^(auto|Ring|Tree|NVLS|NVLSTree|CollnetDirect|CollnetChain|PAT)$ ]] || { echo "invalid --nccl-algo: ${nccl_algo}" >&2; exit 64; }
[[ "${nccl_proto}" =~ ^(auto|Simple|LL|LL128)$ ]] || { echo "invalid --nccl-proto: ${nccl_proto}" >&2; exit 64; }
case "${workload}" in
  tp4_allgather_decode_m16|tp4_allgather_decode_m32|tp4_dp_sumlen_gather_prefill|tp4_allgather_prefill) ;;
  *)
    echo "refusing non-TP4 AllGather workload: ${workload}" >&2
    exit 64
    ;;
esac
if [[ -n "${candidate}" && ! -f "${candidate}" && ! -d "${candidate}" ]]; then
  echo "candidate not found: ${candidate}" >&2
  exit 66
fi
if [[ -n "${candidate}" ]]; then
  candidate="$(realpath -e "${candidate}")"
fi
if [[ "${workload}" == tp4_dp_sumlen_gather_prefill && -n "${candidate}" ]]; then
  echo "SUM_LEN prefill is a stock AllReduce baseline; refusing AllGather candidate" >&2
  exit 64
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
unset NCCL_ALGO NCCL_PROTO SGLANG_NCCL_SO_PATH NCCL_GRAPH_MIXING_SUPPORT
if [[ "${nccl_algo}" != auto ]]; then export NCCL_ALGO="${nccl_algo}"; fi
if [[ "${nccl_proto}" != auto ]]; then export NCCL_PROTO="${nccl_proto}"; fi
export NCCL_DEBUG=TRACE
export NCCL_DEBUG_SUBSYS=INIT,GRAPH,COLL,TUNING,REG,NVLS

kernel_harness_status_before="$(git status --short)"
sglang_status_before="$(git -C "${SGLANG_ROOT}" status --short)"
session="$(date -u +%Y%m%dT%H%M%SZ)"
mode=reference
candidate_args=()
if [[ -n "${candidate}" ]]; then
  mode="paired-$(basename "${candidate}")"
  candidate_args=(--candidate "${candidate}")
fi
run_root="${CAMPAIGN_ROOT}/profiler/tp4/${session}-${workload}-${mode}"
[[ ! -e "${run_root}" ]] || { echo "refusing existing run directory: ${run_root}" >&2; exit 73; }
mkdir -p "${run_root}"

record_incomplete_run() {
  status=$?
  if [[ ${status} -ne 0 ]]; then
    {
      echo "status=INCOMPLETE_INVALID_FOR_PERFORMANCE_CLAIMS"
      echo "exit_code=${status}"
      echo "detected_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
      echo "reason=the locked profiler bundle exited before export and analysis completed"
      echo "compute_processes_at_exit:"
      nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory \
        --format=csv,noheader,nounits 2>&1 || true
    } > "${run_root}/INCOMPLETE.txt"
  fi
}
trap record_incomplete_run EXIT
export NCCL_DEBUG_FILE="${run_root}/nccl.%h.%p.log"
printf '%s\n' "${kernel_harness_status_before}" > "${run_root}/kernel-harness.git-status.txt"
printf '%s\n' "${sglang_status_before}" > "${run_root}/sglang.git-status.txt"
export SERVING_NATIVE_KH_STATUS_BEFORE_FILE="${run_root}/kernel-harness.git-status.txt"
export SERVING_NATIVE_SGLANG_STATUS_BEFORE_FILE="${run_root}/sglang.git-status.txt"

{
  echo "lane=diagnostic_tp4_not_production_tp8"
  echo "workload=${workload}"
  echo "mode=${mode}"
  echo "candidate=${candidate:-NONE_REFERENCE_ONLY}"
  echo "kernel_harness_sha=$(git rev-parse HEAD)"
  echo "sglang_sha=$(git -C "${SGLANG_ROOT}" rev-parse HEAD)"
  echo "cuda_visible_devices=${CUDA_VISIBLE_DEVICES:-UNSET}"
  echo "nccl_algo=${nccl_algo}"
  echo "nccl_proto=${nccl_proto}"
  echo "warmup=${warmup}"
  echo "repeat=${repeat}"
  env | sort | grep -E '^(CUDA|NCCL|NVTE|SGLANG)_' || true
} > "${run_root}/profile.env"
nvidia-smi --query-gpu=index,uuid,name,pci.bus_id,driver_version,clocks.current.sm,clocks.current.memory,pstate --format=csv \
  > "${run_root}/gpu-snapshot.csv"
nvidia-smi topo -m > "${run_root}/topology.txt"
export SERVING_NATIVE_GPU_SNAPSHOT_FILE="${run_root}/gpu-snapshot.csv"
export SERVING_NATIVE_TOPOLOGY_FILE="${run_root}/topology.txt"

prefix="${run_root}/${workload}.${mode}"
assert_no_external_cuda
timeout --signal=TERM --kill-after=30s 900s \
  nsys profile \
  --trace=cuda,nvtx,nccl \
  --nccl-trace=all \
  --cuda-trace-scope=process-tree \
  --trace-fork-before-exec=false \
  --wait=all \
  --cuda-graph-trace=node \
  --cuda-event-trace=true \
  --sample=none \
  --cpuctxsw=none \
  --backtrace=none \
  --gpu-metrics-devices=cuda-visible \
  --gpu-metrics-set=gb10x \
  --gpu-metrics-frequency=10000 \
  --nic-metrics=false \
  --force-overwrite=true \
  --show-output=true \
  --output="${prefix}" \
  serving_native/run.sh "${workload}" \
    --warmup "${warmup}" \
    --repeat "${repeat}" \
    --output "${run_root}/${workload}.${mode}.json" \
    "${candidate_args[@]}" 2>&1 | tee "${run_root}/${workload}.${mode}.log"
assert_no_external_cuda

shopt -s nullglob
nccl_logs=("${run_root}"/nccl.*.log)
{
  echo "# NCCL TRACE decision lines; inspect the original logs for full context."
  if [[ ${#nccl_logs[@]} -eq 0 ]]; then
    echo "NO_NCCL_LOGS_FOUND"
  else
    grep -hE 'AllGather|algorithm|protocol|Algo|Proto|TUNING|Channel|NVLS|P2P' \
      "${nccl_logs[@]}" || true
  fi
} > "${run_root}/nccl-decisions.txt"
shopt -u nullglob

nsys export \
  --type=sqlite \
  --include-json=true \
  --include-blobs=true \
  --force-overwrite=true \
  --output="${prefix}.sqlite" \
  "${prefix}.nsys-rep"
nsys stats \
  --force-overwrite=true \
  --report cuda_gpu_kern_sum:base,cuda_gpu_trace:base,cuda_kern_exec_trace:base,cuda_api_sum,nvtx_sum \
  --format csv \
  --output "${run_root}/nsys-stats" \
  "${prefix}.sqlite"
"${CAMPAIGN_ROOT}/analysis/nsys_collective_report.py" \
  "${prefix}.sqlite" \
  --output "${run_root}/collective-report.json"

trap - EXIT
{
  echo "status=COMPLETE"
  echo "completed_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
} > "${run_root}/COMPLETE.txt"

echo "TP4 profiler artifacts: ${run_root}"
echo "Do not use this trace as TP8 algorithm, protocol, traffic, or latency evidence."
echo "The gb10x NVLink metrics are utilization samples; payload bytes come from NCCL count/dtype."
