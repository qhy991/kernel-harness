#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT=/home/qinhaiyan/glm52-goal-runs/03-dsa_prefill_attention/kernel-harness
SGLANG_ROOT=/home/qinhaiyan/glm52-goal-runs/03-dsa_prefill_attention/sglang
RUN_DIR="$REPO_ROOT/profile/dsa-prefill-trtllm-m4096-dp4-diagnostic-20260722"
RESULT_DIR="$RUN_DIR/results"
REPORT_DIR="$RUN_DIR/reports"
LOG_DIR="$RUN_DIR/logs"
REFERENCE="$REPO_ROOT/serving_native/candidates/reference.py"
WORKLOAD=dsa_trtllm_prefill_m4096_ctx32768_dp4_diag

mkdir -p "$RESULT_DIR" "$REPORT_DIR" "$LOG_DIR" "$RUN_DIR/analysis"
exec > >(tee -a "$LOG_DIR/bundle.log") 2>&1

IFS=',' read -r -a visible_gpus <<< "${CUDA_VISIBLE_DEVICES:-}"
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" || "${#visible_gpus[@]}" -ne 4 ]]; then
  echo "run_four_gpu_bundle.sh requires four scheduler-selected visible GPUs" >&2
  exit 64
fi

export SGLANG_ROOT
export PYTHONPATH="$SGLANG_ROOT/python:$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export FLASHINFER_LOGLEVEL=0

echo "bundle_start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "scheduler_selected_physical_gpus=$CUDA_VISIBLE_DEVICES logical_gpus=0,1,2,3"
nvidia-smi --query-gpu=index,uuid,name,pci.bus_id,pstate,clocks.current.sm,clocks.current.memory,temperature.gpu,power.draw \
  --format=csv,noheader,nounits | tee "$RESULT_DIR/gpus_before.csv"
git -C "$REPO_ROOT" rev-parse HEAD | tee "$RESULT_DIR/kernel_harness_head.txt"
git -C "$SGLANG_ROOT" rev-parse HEAD | tee "$RESULT_DIR/sglang_head.txt"
git -C "$REPO_ROOT" status --short | tee "$RESULT_DIR/kernel_harness_status_before.txt"
git -C "$SGLANG_ROOT" status --short | tee "$RESULT_DIR/sglang_status_before.txt"
sha256sum \
  "$REPO_ROOT/serving_native/runner.py" \
  "$REPO_ROOT/serving_native/workloads.py" \
  "$REFERENCE" \
  | tee "$RESULT_DIR/source_sha256.txt"

run_pair() {
  local tag="$1"
  local output="$RESULT_DIR/$tag.json"
  if [[ -s "$output" ]]; then
    echo "preserving existing paired result $output"
    return
  fi
  echo "paired_start tag=$tag workload=$WORKLOAD world_size=4 repeat=20"
  "$REPO_ROOT/serving_native/run.sh" "$WORKLOAD" \
    --candidate "$REFERENCE" --warmup 5 --repeat 20 --output "$output" \
    >"$LOG_DIR/$tag.log" 2>&1
  jq -c '{workload:.workload.name,world_size:.workload.world_size,reference_rank_max_ms:.reference.median_ms,candidate_rank_max_ms:.candidate.median_ms,speedup:.candidate.speedup,gate:.candidate.passes_3pct_median_gate}' "$output"
}

for index in 01 02 03; do
  run_pair "dp4_stock_stock_$index"
done

if [[ ! -s "$REPORT_DIR/nsys-dp4-stock.nsys-rep" ]]; then
  echo "nsys_start variant=dp4-stock world_size=4"
  nsys profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none \
    --trace-fork-before-exec=true --wait=all --force-overwrite=true \
    --output="$REPORT_DIR/nsys-dp4-stock" \
    "$REPO_ROOT/serving_native/run.sh" "$WORKLOAD" \
    --warmup 3 --repeat 8 --output "$RESULT_DIR/profile_dp4_stock.json" \
    >"$LOG_DIR/nsys-dp4-stock.log" 2>&1
fi

nvidia-smi --query-gpu=index,uuid,name,pci.bus_id,pstate,clocks.current.sm,clocks.current.memory,temperature.gpu,power.draw \
  --format=csv,noheader,nounits | tee "$RESULT_DIR/gpus_after.csv"
echo "bundle_end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
