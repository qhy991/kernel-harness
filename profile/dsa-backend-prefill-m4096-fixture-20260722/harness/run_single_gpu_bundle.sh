#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT=/home/qinhaiyan/glm52-goal-runs/03-dsa_prefill_attention/kernel-harness
SGLANG_ROOT=/home/qinhaiyan/glm52-goal-runs/03-dsa_prefill_attention/sglang
RUN_DIR="$REPO_ROOT/profile/dsa-backend-prefill-m4096-fixture-20260722"
HARNESS_DIR="$RUN_DIR/harness"
RESULT_DIR="$RUN_DIR/results"
REPORT_DIR="$RUN_DIR/reports"
LOG_DIR="$RUN_DIR/logs"
REFERENCE="$REPO_ROOT/serving_native/candidates/reference.py"
WORKLOAD=dsa_backend_prefill_m4096_ctx32768_fixture

mkdir -p "$RESULT_DIR" "$REPORT_DIR" "$LOG_DIR" "$RUN_DIR/analysis"
exec > >(tee -a "$LOG_DIR/bundle.log") 2>&1

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" || "${CUDA_VISIBLE_DEVICES}" == *,* ]]; then
  echo "run_single_gpu_bundle.sh requires one scheduler-selected CUDA_VISIBLE_DEVICES" >&2
  exit 64
fi

export SGLANG_ROOT
export PYTHONPATH="$SGLANG_ROOT/python:$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export FLASHINFER_LOGLEVEL=0

echo "bundle_start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "scheduler_selected_physical_gpu=$CUDA_VISIBLE_DEVICES logical_gpu=0"
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" \
  --query-gpu=index,uuid,name,pci.bus_id,pstate,clocks.current.sm,clocks.current.memory,temperature.gpu,power.draw \
  --format=csv,noheader,nounits | tee "$RESULT_DIR/gpu_before_zeroed_v2.csv"
git -C "$REPO_ROOT" rev-parse HEAD | tee "$RESULT_DIR/kernel_harness_head_zeroed_v2.txt"
git -C "$SGLANG_ROOT" rev-parse HEAD | tee "$RESULT_DIR/sglang_head_zeroed_v2.txt"
git -C "$REPO_ROOT" status --short | tee "$RESULT_DIR/kernel_harness_status_before_zeroed_v2.txt"
git -C "$SGLANG_ROOT" status --short | tee "$RESULT_DIR/sglang_status_before_zeroed_v2.txt"
sha256sum \
  "$REPO_ROOT/serving_native/dsa_backend_fixture.py" \
  "$REPO_ROOT/serving_native/runner.py" \
  "$REPO_ROOT/serving_native/workloads.py" \
  "$SGLANG_ROOT/python/sglang/srt/layers/attention/dsa_backend.py" \
  | tee "$RESULT_DIR/source_sha256_zeroed_v2.txt"

if [[ ! -s "$RESULT_DIR/backend_hit_trace_zeroed_v2.json" ]]; then
  "$REPO_ROOT/.venv/bin/python" "$HARNESS_DIR/probe_backend.py" \
    --output "$RESULT_DIR/backend_hit_trace_zeroed_v2.json" \
    >"$LOG_DIR/backend_hit_trace_zeroed_v2.log" 2>&1
  jq -c '{class:.entry.class,impl:.entry.dsa_prefill_impl,leaf_hits:.leaf_hit_count,leaf_backend:.leaf.backend,query:.leaf.query.shape,kv:.leaf.kv_cache.shape,seq:[.leaf.seq_lens_min,.leaf.seq_lens_max],capturing:.leaf.capturing}' \
    "$RESULT_DIR/backend_hit_trace_zeroed_v2.json"
fi

run_pair() {
  local tag="$1"
  local output="$RESULT_DIR/$tag.json"
  if [[ -s "$output" ]]; then
    echo "preserving existing paired result $output"
    return
  fi
  echo "paired_start tag=$tag workload=$WORKLOAD repeat=20"
  "$REPO_ROOT/serving_native/run.sh" "$WORKLOAD" \
    --candidate "$REFERENCE" --warmup 5 --repeat 20 --output "$output" \
    >"$LOG_DIR/$tag.log" 2>&1
  jq -c '{workload:.workload.name,reference_ms:.reference.median_ms,candidate_ms:.candidate.median_ms,speedup:.candidate.speedup,gate:.candidate.passes_3pct_median_gate}' "$output"
}

for index in 01 02 03; do
  run_pair "backend_zeroed_stock_stock_$index"
done

if [[ ! -s "$REPORT_DIR/nsys-backend-zeroed-stock.nsys-rep" ]]; then
  echo "nsys_start variant=backend-zeroed-stock"
  nsys profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none \
    --force-overwrite=true --output="$REPORT_DIR/nsys-backend-zeroed-stock" \
    "$REPO_ROOT/.venv/bin/python" "$HARNESS_DIR/profile_backend.py" \
    --warmup 5 --iterations 20 --output "$RESULT_DIR/profile_backend_zeroed_stock.json" \
    >"$LOG_DIR/nsys-backend-zeroed-stock.log" 2>&1
fi

nvidia-smi -i "$CUDA_VISIBLE_DEVICES" \
  --query-gpu=index,uuid,name,pci.bus_id,pstate,clocks.current.sm,clocks.current.memory,temperature.gpu,power.draw \
  --format=csv,noheader,nounits | tee "$RESULT_DIR/gpu_after_zeroed_v2.csv"
echo "bundle_end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
