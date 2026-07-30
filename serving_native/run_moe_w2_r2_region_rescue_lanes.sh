#!/usr/bin/env bash
# GLM-5.2 moe_down_proj (W2) decode round-2: run the complete graph-only lane
# set inside ONE GPU lease.
#
# One lease matters: the four B200s on this host are not interchangeable, so a
# leaf lane and its region lane must be compared on the same physical GPU.
#
# Graph lanes are timed with SGLANG_GLM52_W2_GRAPH_ONLY=0.  That is legitimate
# because the r1 GPU contract property D proved the captured graph is identical
# with graph-only on and off, so a graph lane timed with the env off replays
# exactly what production graph-only replays.  Eager selection never happens in
# these lanes -- every lane is --execution-mode cuda_graph.
#
# Usage (must be wrapped by with_hotspot_gpu.sh):
#   with_hotspot_gpu.sh -- serving_native/run_moe_w2_r2_region_rescue_lanes.sh RESULTS_DIR
set -euo pipefail

results_dir="${1:?usage: run_moe_w2_r2_region_rescue_lanes.sh RESULTS_DIR}"
harness_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${KERNEL_HARNESS_PYTHON:-python3}"
candidate="serving_native/candidates/moe_w2_hotspot_bm16_auto.py"

mkdir -p "$results_dir"
cd "$harness_root"

export SGLANG_GLM52_W2_GRAPH_ONLY=0

{
  echo "physical_gpu=${GLM52_PHYSICAL_GPU:-unknown}"
  echo "physical_gpu_uuid=${GLM52_PHYSICAL_GPU_UUID:-unknown}"
  echo "started_utc=$(date -u +%FT%TZ)"
  nvidia-smi --query-gpu=uuid,clocks.sm,clocks.mem,power.limit,temperature.gpu \
    --format=csv,noheader 2>/dev/null || true
} >"$results_dir/lease.txt"

status=0
for expected_m in 4 5 8 9; do
  for lane in decode region_decode; do
    task="moe_w2_hotspot_${lane}_em${expected_m}"
    case "$lane" in
      decode) label="graph_leaf_em${expected_m}" ;;
      *)      label="graph_region_em${expected_m}" ;;
    esac
    echo "=== $task -> $label ===" >&2
    if ! "$python_bin" serving_native/runner.py \
        --task "$task" \
        --candidate "$candidate" \
        --execution-mode cuda_graph \
        --series 3 --repeat 50 --warmup 5 \
        --output "$results_dir/${label}.json" >"$results_dir/${label}.log" 2>&1; then
      echo "LANE FAILED: $task (see ${label}.log)" >&2
      status=1
    fi
  done
done

echo "finished_utc=$(date -u +%FT%TZ)" >>"$results_dir/lease.txt"
exit "$status"
