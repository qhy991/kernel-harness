#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT=/home/qinhaiyan/glm52-goal-runs/03-dsa_prefill_attention/kernel-harness
SGLANG_ROOT=/home/qinhaiyan/glm52-goal-runs/03-dsa_prefill_attention/sglang
RUN_DIR="$REPO_ROOT/profile/dsa-prefill-trtllm-m4096-tactic-oracle-20260722"
HARNESS_DIR="$RUN_DIR/harness"
RESULT_DIR="$RUN_DIR/results"
REPORT_DIR="$RUN_DIR/reports"
LOG_DIR="$RUN_DIR/logs"
CANDIDATE="$REPO_ROOT/serving_native/candidates/dsa_prefill_swaps_tactic"
REFERENCE="$REPO_ROOT/serving_native/candidates/reference.py"
WORKLOAD=dsa_trtllm_prefill_m4096_ctx32768

mkdir -p "$RESULT_DIR" "$REPORT_DIR" "$LOG_DIR" "$RUN_DIR/analysis"
exec > >(tee -a "$LOG_DIR/bundle.log") 2>&1

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" || "${CUDA_VISIBLE_DEVICES}" == *,* ]]; then
  echo "run_single_gpu_bundle.sh requires one scheduler-selected CUDA_VISIBLE_DEVICES" >&2
  exit 64
fi

export SGLANG_ROOT
export PYTHONPATH="$SGLANG_ROOT/python:$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export FLASHINFER_LOGLEVEL=0
export FLASHINFER_JIT_LINEINFO=1

echo "bundle_start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "scheduler_selected_physical_gpu=$CUDA_VISIBLE_DEVICES logical_gpu=0"

if [[ ! -s "$RESULT_DIR/metadata_before_v2.json" ]]; then
  "$REPO_ROOT/.venv/bin/python" "$HARNESS_DIR/collect_metadata.py" \
    --repo "$REPO_ROOT" --sglang "$SGLANG_ROOT" --candidate "$CANDIDATE" \
    --stage before --output "$RESULT_DIR/metadata_before_v2.json"
fi

run_pair() {
  local tag="$1"
  local tile="$2"
  local candidate="$3"
  local workload="${4:-$WORKLOAD}"
  local repeat="${5:-30}"
  local output="$RESULT_DIR/$tag.json"
  if [[ -s "$output" ]]; then
    echo "preserving existing paired result $output"
    return
  fi
  echo "paired_start tag=$tag tile=$tile workload=$workload repeat=$repeat"
  GLM52_DSA_SWAPS_TILE_Q="$tile" \
    "$REPO_ROOT/serving_native/run.sh" "$workload" \
    --candidate "$candidate" --warmup 5 --repeat "$repeat" --output "$output" \
    >"$LOG_DIR/$tag.log" 2>&1
  jq -c '{workload:.workload.name,reference_ms:.reference.median_ms,candidate_ms:.candidate.median_ms,speedup:.candidate.speedup,gate:.candidate.passes_3pct_median_gate}' "$output"
}

for index in 01 02 03; do
  run_pair "stock_stock_$index" 32 "$REFERENCE"
done
for index in 01 02 03; do
  run_pair "swaps_q32_$index" 32 "$CANDIDATE"
done
for index in 01 02 03; do
  run_pair "swaps_q16_$index" 16 "$CANDIDATE"
done

run_pair "correctness_q32_trailing" 32 "$CANDIDATE" \
  dsa_trtllm_prefill_m4096_ctx32768_trailing 10
run_pair "correctness_q16_trailing" 16 "$CANDIDATE" \
  dsa_trtllm_prefill_m4096_ctx32768_trailing 10
run_pair "correctness_fallback_8seq" 32 "$CANDIDATE" \
  dsa_trtllm_prefill_m4096_8seq_ctx4096_each 5

profile_args() {
  local variant="$1"
  if [[ "$variant" == stock ]]; then
    printf '%s\n' --variant stock
  else
    printf '%s\n' --variant "$variant" --candidate "$CANDIDATE"
  fi
}

run_nsys() {
  local variant="$1"
  local report="$REPORT_DIR/nsys-$variant"
  if [[ -s "$report.nsys-rep" ]]; then
    echo "preserving existing nsys report $report.nsys-rep"
    return
  fi
  echo "nsys_start variant=$variant"
  mapfile -t args < <(profile_args "$variant")
  GLM52_DSA_SWAPS_TILE_Q="${variant#q}" \
    nsys profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none \
    --force-overwrite=true --output="$report" \
    "$REPO_ROOT/.venv/bin/python" "$HARNESS_DIR/profile_leaf.py" \
    "${args[@]}" --warmup 5 --iterations 25 \
    --trace-output "$RESULT_DIR/trace-$variant.json" \
    >"$LOG_DIR/nsys-$variant.log" 2>&1
}

kernel_regex() {
  case "$1" in
    stock) printf '%s\n' 'regex:.*StaticTokenSparse.*Q64Kv128PersistentKeepsAbForGen.*' ;;
    q32) printf '%s\n' 'regex:.*StaticTokenSparse.*Q32Kv128PersistentSwapsAbForGen.*' ;;
    q16) printf '%s\n' 'regex:.*StaticTokenSparse.*Q16Kv128PersistentSwapsAbForGen.*' ;;
    *) return 64 ;;
  esac
}

run_ncu() {
  local variant="$1"
  local mode="$2"
  local report="$REPORT_DIR/ncu-$mode-$variant"
  if [[ -s "$report.ncu-rep" ]]; then
    echo "preserving existing NCU report $report.ncu-rep"
    return
  fi
  echo "ncu_start variant=$variant mode=$mode"
  mapfile -t args < <(profile_args "$variant")
  local regex
  regex="$(kernel_regex "$variant")"
  local sections=(--set "$mode")
  if [[ "$mode" == full ]]; then
    sections+=(--section PmSampling --section PmSampling_WarpStates)
  else
    sections+=(--section SourceCounters)
  fi
  GLM52_DSA_SWAPS_TILE_Q="${variant#q}" \
    ncu "${sections[@]}" -k "$regex" -c 1 -f -o "$report" \
    "$REPO_ROOT/.venv/bin/python" "$HARNESS_DIR/profile_leaf.py" \
    "${args[@]}" --warmup 1 --iterations 1 \
    >"$LOG_DIR/ncu-$mode-$variant.log" 2>&1
}

for variant in stock q32 q16; do
  run_nsys "$variant"
done
for variant in stock q32 q16; do
  run_ncu "$variant" full
  run_ncu "$variant" source
done

if [[ ! -s "$RESULT_DIR/metadata_after_v2.json" ]]; then
  "$REPO_ROOT/.venv/bin/python" "$HARNESS_DIR/collect_metadata.py" \
    --repo "$REPO_ROOT" --sglang "$SGLANG_ROOT" --candidate "$CANDIDATE" \
    --stage after --output "$RESULT_DIR/metadata_after_v2.json"
fi

echo "bundle_end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
