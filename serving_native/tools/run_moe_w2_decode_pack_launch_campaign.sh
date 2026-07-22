#!/usr/bin/env bash
# Run only as the direct command of with_all_gpus_lock.sh. That wrapper owns
# physical GPUs 0,1,2,3 for this entire serialized campaign. This script never
# acquires the lock itself.
set -uo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "usage: $0 OUTPUT_DIR [STOCK_DEEPEP_OVERLAY]" >&2
  exit 64
fi

readonly OUTPUT_DIR="$(realpath -m -- "$1")"
readonly SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
readonly HARNESS_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd -P)"
readonly SGLANG_ROOT="$(cd "$HARNESS_ROOT/../sglang" && pwd -P)"
readonly PY="$HARNESS_ROOT/.venv/bin/python"
readonly RUNNER="$HARNESS_ROOT/serving_native/run.sh"
readonly RUNTIME_PROBE="$SCRIPT_DIR/deepep_runtime_probe.py"
readonly GRAPH_CHECK="$SCRIPT_DIR/moe_w2_graph_replay_check.py"
readonly OVERLAP_ABI_CHECK="$SCRIPT_DIR/check_moe_overlap_abi.py"
readonly SUMMARIZER="$SCRIPT_DIR/summarize_moe_w2_decode_pack_launch.py"
readonly STOCK_OVERLAY="$(realpath -m -- "${2:-$SGLANG_ROOT/build/deepep-overlay}")"
readonly DIRECT_CANDIDATE="$HARNESS_ROOT/serving_native/candidates/moe_w2_direct_launch.py"
readonly REUSE_CANDIDATE="$HARNESS_ROOT/serving_native/candidates/moe_w2_reuse_output_floor.py"
readonly REGISTRY_CANDIDATE="$HARNESS_ROOT/serving_native/candidates/moe_w2_registry_integration.py"
readonly LOCK_ROOT="/home/qinhaiyan/glm52-goal-runs/locks"
readonly EXPECTED_STOCK_DEEPEP_SHA256="3e857a1c88023e3a459d4848d20008f93a7766e86934b349420b836070abedb0"
readonly EXPECTED_DIRECT_CANDIDATE_SHA256="adf40fbb62acd5c49a26fa4a67889efb0cd1b921ad7373cd2be3017638d50401"
readonly EXPECTED_REUSE_CANDIDATE_SHA256="3115a04adf44db60ab09b8f164b71b25864807023560d4b3d3ad12326cfb9e93"
readonly EXPECTED_REGISTRY_CANDIDATE_SHA256="59530cfdd23531524de0152e97c6bc39fc39b54398d461319637dafa60d99109"

if [[ "${CUDA_VISIBLE_DEVICES:-}" != "0,1,2,3" ]]; then
  echo "refusing campaign without wrapper-provided CUDA_VISIBLE_DEVICES=0,1,2,3" >&2
  exit 64
fi
lock_descriptors=(8 9 10 11 12)
lock_names=(all4.intent.lock gpu0.lock gpu1.lock gpu2.lock gpu3.lock)
for index in "${!lock_descriptors[@]}"; do
  descriptor="${lock_descriptors[$index]}"
  expected="$LOCK_ROOT/${lock_names[$index]}"
  actual="$(readlink "/proc/$$/fd/$descriptor" 2>/dev/null || true)"
  if [[ "$actual" != "$expected" ]]; then
    echo "refusing campaign without inherited all-GPU lock fd $descriptor: $actual" >&2
    exit 64
  fi
done
if [[ -n "${RANK:-}" || -n "${LOCAL_RANK:-}" || -n "${WORLD_SIZE:-}" ]]; then
  echo "refusing to start the campaign from inside a distributed rank" >&2
  exit 64
fi
if [[ -e "$OUTPUT_DIR" ]]; then
  echo "refusing to overwrite campaign directory: $OUTPUT_DIR" >&2
  exit 64
fi
case "$OUTPUT_DIR/" in
  "$HARNESS_ROOT/"*|"$SGLANG_ROOT/"*)
    echo "campaign output must be outside both source worktrees: $OUTPUT_DIR" >&2
    exit 64
    ;;
esac
if [[ ! -x "$PY" || ! -x "$RUNNER" || ! -x "$GRAPH_CHECK" || ! -x "$OVERLAP_ABI_CHECK" || ! -f "$SUMMARIZER" || ! -f "$DIRECT_CANDIDATE" || ! -f "$REUSE_CANDIDATE" || ! -f "$REGISTRY_CANDIDATE" ]]; then
  echo "isolated harness executables are missing" >&2
  exit 64
fi
if [[ ! -d "$SGLANG_ROOT/python/sglang" ]]; then
  echo "isolated sibling SGLang source is missing: $SGLANG_ROOT" >&2
  exit 64
fi
if ! command -v nsys >/dev/null 2>&1; then
  echo "nsys is required for the complete campaign" >&2
  exit 64
fi

verify_candidate_sha256() {
  local path="$1"
  local expected="$2"
  local actual
  actual="$(sha256sum "$path" | awk '{print $1}')"
  if [[ "$actual" != "$expected" ]]; then
    echo "candidate hash mismatch for $path: $actual (expected $expected)" >&2
    exit 64
  fi
}
verify_candidate_sha256 "$DIRECT_CANDIDATE" "$EXPECTED_DIRECT_CANDIDATE_SHA256"
verify_candidate_sha256 "$REUSE_CANDIDATE" "$EXPECTED_REUSE_CANDIDATE_SHA256"
verify_candidate_sha256 "$REGISTRY_CANDIDATE" "$EXPECTED_REGISTRY_CANDIDATE_SHA256"

mkdir -p "$OUTPUT_DIR/logs" "$OUTPUT_DIR/results" "$OUTPUT_DIR/profiles" \
  "$OUTPUT_DIR/commands"
readonly MANIFEST="$OUTPUT_DIR/manifest.tsv"
readonly SUMMARY="$OUTPUT_DIR/summary.txt"
printf 'label\tphase\ttopology\tevidence_scope\tstatus\texit_code\tlog\tcommand_file\n' \
  >"$MANIFEST"

export SGLANG_ROOT
export SGLANG_DIR="$SGLANG_ROOT"
export KERNEL_HARNESS_PYTHON="$PY"
export DEEPEP_OVERLAY_ROLE=stock
export SGLANG_GLM52_OPT=0
export SGLANG_ENABLE_JIT_DEEPGEMM=1
export SGLANG_DEEPGEMM_PDL=1
export SGLANG_OPT_USE_JIT_EP_ACTIVATION=1
export SGLANG_MASKED_GEMM_FAST_ACT=0
export SGLANG_OPT_FIX_MEGA_MOE_MEMORY=0
export SGLANG_OPT_SWIGLU_CLAMP_FUSION=1
export SGLANG_BLACKWELL_OVERLAP_SHARED_EXPERTS_OUTSIDE_SBO=0
export SGLANG_DEEPGEMM_ON_H20=0
export SGLANG_DEEPEP_BF16_DISPATCH=0
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=128
export SGLANG_DEEPEP_LL_COMBINE_SEND_NUM_SMS=32
export SGLANG_GLM52_OPT_HIT_FILE="$OUTPUT_DIR/glm52_opt_hits.json"

deepep_available=0
deepep_extension=
if [[ -f "$STOCK_OVERLAY/deep_ep/__init__.py" ]]; then
  shopt -s nullglob
  deepep_extensions=("$STOCK_OVERLAY"/deep_ep_cpp*.so)
  shopt -u nullglob
  if [[ ${#deepep_extensions[@]} -ne 1 ]]; then
    echo "expected exactly one stock DeepEP extension in $STOCK_OVERLAY" >&2
    exit 64
  fi
  deepep_extension="${deepep_extensions[0]}"
  actual_deepep_sha256="$(sha256sum "$deepep_extension" | awk '{print $1}')"
  if [[ "$actual_deepep_sha256" != "$EXPECTED_STOCK_DEEPEP_SHA256" ]]; then
    echo "stock DeepEP extension hash mismatch: $actual_deepep_sha256" >&2
    exit 64
  fi
  deepep_available=1
  export PYTHONPATH="$STOCK_OVERLAY:$SGLANG_ROOT/python:$HARNESS_ROOT:${PYTHONPATH:-}"
else
  export PYTHONPATH="$SGLANG_ROOT/python:$HARNESS_ROOT:${PYTHONPATH:-}"
fi

failures=0
skipped=0
last_exit_code=0

write_command_file() {
  local destination="$1"
  shift
  {
    printf '# Requires /home/qinhaiyan/glm52-goal-runs/with_all_gpus_lock.sh; do not replay bare.\n'
    printf '%q ' "$@"
    printf '\n'
  } >"$destination"
}

run_one() {
  local label="$1"
  local phase="$2"
  local topology="$3"
  local evidence_scope="$4"
  shift 4
  local log="$OUTPUT_DIR/logs/${label}.log"
  local command_file="$OUTPUT_DIR/commands/${label}.command.txt"
  write_command_file "$command_file" "$@"
  "$@" >"$log" 2>&1
  local status=$?
  last_exit_code=$status
  local manifest_status=PASS
  if [[ $status -ne 0 ]]; then
    manifest_status=FAIL
    failures=$((failures + 1))
  fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$label" "$phase" "$topology" "$evidence_scope" "$manifest_status" \
    "$status" "$log" "$command_file" >>"$MANIFEST"
  return 0
}

record_skip() {
  local label="$1"
  local phase="$2"
  local topology="$3"
  local evidence_scope="$4"
  local reason="$5"
  local log="$OUTPUT_DIR/logs/${label}.log"
  local command_file="$OUTPUT_DIR/commands/${label}.command.txt"
  printf '%s\n' "$reason" >"$log"
  printf 'SKIPPED: %s\n' "$reason" >"$command_file"
  printf '%s\t%s\t%s\t%s\tSKIP\t-\t%s\t%s\n' \
    "$label" "$phase" "$topology" "$evidence_scope" "$log" \
    "$command_file" >>"$MANIFEST"
  skipped=$((skipped + 1))
}

capture_source_provenance() {
  echo "captured_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "hostname=$(hostname)"
  echo "cuda_visible_devices=${CUDA_VISIBLE_DEVICES}"
  echo "kernel_harness_root=$HARNESS_ROOT"
  echo "kernel_harness_commit=$(git -C "$HARNESS_ROOT" rev-parse HEAD)"
  echo "kernel_harness_branch=$(git -C "$HARNESS_ROOT" branch --show-current)"
  echo "kernel_harness_status_begin"
  git -C "$HARNESS_ROOT" status --short
  echo "kernel_harness_status_end"
  echo "sglang_root=$SGLANG_ROOT"
  echo "sglang_commit=$(git -C "$SGLANG_ROOT" rev-parse HEAD)"
  echo "sglang_branch=$(git -C "$SGLANG_ROOT" branch --show-current)"
  echo "sglang_status_begin"
  git -C "$SGLANG_ROOT" status --short
  echo "sglang_status_end"
  echo "python=$PY"
  "$PY" --version
  echo "stock_deepep_overlay=$STOCK_OVERLAY"
  echo "stock_deepep_overlay_available=$deepep_available"
  if [[ $deepep_available -eq 1 ]]; then
    echo "stock_deepep_extension=$deepep_extension"
    echo "stock_deepep_extension_sha256=$(sha256sum "$deepep_extension" | awk '{print $1}')"
  fi
  if command -v nsys >/dev/null 2>&1; then
    echo "nsys=$(command -v nsys)"
    nsys --version
  else
    echo "nsys=unavailable"
  fi
}

run_one source_provenance setup locked_4gpu_host \
  provenance_not_performance_evidence capture_source_provenance
run_one check_env setup locked_4gpu_host provenance_not_performance_evidence \
  "$PY" "$HARNESS_ROOT/testbench/bin/check_env.py"
if [[ $last_exit_code -ne 0 ]]; then
  {
    echo "failures=$failures"
    echo "skipped=$skipped"
    echo "manifest=$MANIFEST"
    echo "campaign_aborted=check_env failed before measurements"
    echo "topology_policy=EP4 rows are diagnostics only; EP8 acceptance remains external"
  } >"$SUMMARY"
  echo "campaign aborted after check_env failure; see $MANIFEST" >&2
  exit 2
fi
run_one workload_catalog setup cpu_catalog_under_locked_campaign \
  provenance_not_performance_evidence "$RUNNER" --list
run_one overlap_abi_check setup cpu_mocked_abi_under_locked_campaign \
  overlap_recipe_signal_return_contract \
  "$PY" "$OVERLAP_ABI_CHECK" \
  --output "$OUTPUT_DIR/results/overlap_abi_check.json"
run_one nvidia_smi_topology setup physical_4gpu_host \
  provenance_not_performance_evidence nvidia-smi topo -m
run_one nvidia_smi_nvlink setup physical_4gpu_host \
  provenance_not_performance_evidence nvidia-smi nvlink --status
run_one nvidia_smi_state setup physical_4gpu_host \
  provenance_not_performance_evidence nvidia-smi \
  --query-gpu=index,uuid,name,pci.bus_id,pstate,clocks.current.sm,clocks.current.memory,power.draw,temperature.gpu \
  --format=csv

if [[ $deepep_available -eq 1 && -f "$RUNTIME_PROBE" ]]; then
  run_one deepep_runtime_probe setup ep4_runtime_probe \
    diagnostic_ep4_not_production "$PY" "$RUNTIME_PROBE" \
    --output "$OUTPUT_DIR/runtime_probe.json"
else
  record_skip deepep_runtime_probe setup ep4_runtime_probe \
    diagnostic_ep4_not_production \
    "stock DeepEP overlay or runtime probe is unavailable: $STOCK_OVERLAY"
fi

# These one-GPU workloads retain the production EP8-local expert count and
# slab shape, but they do not constitute eight-rank execution or acceptance.
component_workloads=(
  moe_w13_grouped_decode_m16
  moe_swiglu_quant_decode_m16
  moe_w2_grouped_decode_m16
  moe_w13_grouped_decode_m32
  moe_swiglu_quant_decode_m32
  moe_w2_grouped_decode_m32
)
handoff_workloads=(
  moe_w2_handoff_decode_m16
  moe_w2_handoff_decode_m32
)
compute_region_workloads=(
  moe_compute_region_decode_m16
  moe_compute_region_decode_m32
)
isolated_w2_workloads=(
  moe_w2_grouped_decode_m16
  moe_w2_grouped_decode_m32
)
source_exact_w2_workloads=(
  moe_w2_grouped_decode_m16_current_source_m5
  moe_w2_grouped_decode_m32_current_source_m9
)
source_exact_handoff_workloads=(
  moe_w2_handoff_decode_m16_current_source_m5
  moe_w2_handoff_decode_m32_current_source_m9
)
source_exact_compute_region_workloads=(
  moe_compute_region_decode_m16_current_source_m5
  moe_compute_region_decode_m32_current_source_m9
)

for trial in 1 2 3; do
  for workload in "${component_workloads[@]}"; do
    run_one "component_${workload}_trial${trial}" baseline \
      single_gpu_plan_catalog_shape \
      single_gpu_plan_catalog_component_not_current_sglang \
      "$RUNNER" "$workload" --warmup 3 --repeat 10 \
      --output "$OUTPUT_DIR/results/${workload}_trial${trial}.json"
  done
  for workload in "${handoff_workloads[@]}"; do
    run_one "handoff_${workload}_trial${trial}" baseline \
      single_gpu_plan_catalog_shape \
      single_gpu_plan_catalog_handoff_not_current_sglang \
      "$RUNNER" "$workload" --warmup 3 --repeat 10 \
      --output "$OUTPUT_DIR/results/${workload}_trial${trial}.json"
  done
  for workload in "${compute_region_workloads[@]}"; do
    run_one "compute_region_${workload}_trial${trial}" baseline \
      single_gpu_plan_catalog_shape \
      single_gpu_plan_catalog_compute_region_not_current_sglang \
      "$RUNNER" "$workload" --warmup 3 --repeat 10 \
      --output "$OUTPUT_DIR/results/${workload}_trial${trial}.json"
  done
  for workload in "${isolated_w2_workloads[@]}"; do
    run_one "direct_${workload}_trial${trial}" paired_attempt \
      single_gpu_plan_catalog_shape \
      diagnostic_direct_launch_plan_catalog_not_overlap_safe \
      "$RUNNER" "$workload" --candidate "$DIRECT_CANDIDATE" \
      --warmup 3 --repeat 10 \
      --output "$OUTPUT_DIR/results/direct_${workload}_trial${trial}.json"
    run_one "registry_${workload}_trial${trial}" paired_integration \
      single_gpu_plan_catalog_shape \
      diagnostic_registry_integration_plan_catalog_not_current_sglang_or_ep8 \
      "$RUNNER" "$workload" --candidate "$REGISTRY_CANDIDATE" \
      --warmup 3 --repeat 10 \
      --output "$OUTPUT_DIR/results/registry_${workload}_trial${trial}.json"
  done
  for workload in "${source_exact_w2_workloads[@]}"; do
    run_one "source_exact_${workload}_trial${trial}" baseline \
      single_gpu_current_sglang_shape \
      single_gpu_current_sglang_w2_component \
      "$RUNNER" "$workload" --warmup 3 --repeat 10 \
      --output "$OUTPUT_DIR/results/${workload}_trial${trial}.json"
    run_one "direct_${workload}_trial${trial}" paired_attempt \
      single_gpu_current_sglang_shape \
      diagnostic_direct_launch_current_sglang_not_overlap_safe \
      "$RUNNER" "$workload" --candidate "$DIRECT_CANDIDATE" \
      --warmup 3 --repeat 10 \
      --output "$OUTPUT_DIR/results/direct_${workload}_trial${trial}.json"
    run_one "registry_${workload}_trial${trial}" paired_integration \
      single_gpu_current_sglang_shape \
      diagnostic_registry_integration_current_source_not_ep8 \
      "$RUNNER" "$workload" --candidate "$REGISTRY_CANDIDATE" \
      --warmup 3 --repeat 10 \
      --output "$OUTPUT_DIR/results/registry_${workload}_trial${trial}.json"
  done
  for workload in "${source_exact_handoff_workloads[@]}"; do
    run_one "source_exact_${workload}_trial${trial}" baseline \
      single_gpu_current_sglang_shape \
      single_gpu_current_sglang_handoff_component \
      "$RUNNER" "$workload" --warmup 3 --repeat 10 \
      --output "$OUTPUT_DIR/results/${workload}_trial${trial}.json"
    run_one "direct_${workload}_trial${trial}" paired_attempt \
      single_gpu_current_sglang_shape \
      diagnostic_direct_launch_current_sglang_not_overlap_safe \
      "$RUNNER" "$workload" --candidate "$DIRECT_CANDIDATE" \
      --warmup 3 --repeat 10 \
      --output "$OUTPUT_DIR/results/direct_${workload}_trial${trial}.json"
    run_one "reuse_${workload}_trial${trial}" paired_floor \
      single_gpu_current_sglang_shape \
      diagnostic_output_reuse_current_sglang_not_concurrency_safe \
      "$RUNNER" "$workload" --candidate "$REUSE_CANDIDATE" \
      --warmup 3 --repeat 10 \
      --output "$OUTPUT_DIR/results/reuse_${workload}_trial${trial}.json"
    run_one "registry_${workload}_trial${trial}" paired_integration \
      single_gpu_current_sglang_shape \
      diagnostic_registry_integration_current_source_not_ep8 \
      "$RUNNER" "$workload" --candidate "$REGISTRY_CANDIDATE" \
      --warmup 3 --repeat 10 \
      --output "$OUTPUT_DIR/results/registry_${workload}_trial${trial}.json"
  done
  for workload in "${source_exact_compute_region_workloads[@]}"; do
    run_one "source_exact_${workload}_trial${trial}" baseline \
      single_gpu_current_sglang_shape \
      single_gpu_current_sglang_compute_region_without_deepep \
      "$RUNNER" "$workload" --warmup 3 --repeat 10 \
      --output "$OUTPUT_DIR/results/${workload}_trial${trial}.json"
  done
  for workload in "${handoff_workloads[@]}"; do
    run_one "direct_${workload}_trial${trial}" paired_attempt \
      single_gpu_plan_catalog_shape \
      diagnostic_direct_launch_plan_catalog_not_overlap_safe \
      "$RUNNER" "$workload" --candidate "$DIRECT_CANDIDATE" \
      --warmup 3 --repeat 10 \
      --output "$OUTPUT_DIR/results/direct_${workload}_trial${trial}.json"
    run_one "reuse_${workload}_trial${trial}" paired_floor \
      single_gpu_plan_catalog_shape \
      diagnostic_output_reuse_plan_catalog_not_concurrency_safe \
      "$RUNNER" "$workload" --candidate "$REUSE_CANDIDATE" \
      --warmup 3 --repeat 10 \
      --output "$OUTPUT_DIR/results/reuse_${workload}_trial${trial}.json"
    run_one "registry_${workload}_trial${trial}" paired_integration \
      single_gpu_plan_catalog_shape \
      diagnostic_registry_integration_plan_catalog_not_current_sglang_or_ep8 \
      "$RUNNER" "$workload" --candidate "$REGISTRY_CANDIDATE" \
      --warmup 3 --repeat 10 \
      --output "$OUTPUT_DIR/results/registry_${workload}_trial${trial}.json"
  done
done

graph_workloads=(
  "${handoff_workloads[@]}"
  "${compute_region_workloads[@]}"
  "${source_exact_handoff_workloads[@]}"
  "${source_exact_compute_region_workloads[@]}"
)
for workload in "${graph_workloads[@]}"; do
  if [[ "$workload" == *current_source* ]]; then
    graph_topology=single_gpu_current_sglang_shape
    graph_scope=single_gpu_current_sglang_graph_component_not_deepep
  else
    graph_topology=single_gpu_plan_catalog_shape
    graph_scope=single_gpu_plan_catalog_graph_component_not_current_sglang
  fi
  run_one "graph_${workload}" graph_replay "$graph_topology" \
    "$graph_scope" \
    "$PY" "$GRAPH_CHECK" "$workload" --replays 5 \
    --output "$OUTPUT_DIR/results/graph_${workload}.json"
  if [[ "$workload" == moe_w2_handoff_* ]]; then
    run_one "graph_direct_${workload}" graph_replay "$graph_topology" \
      "diagnostic_direct_launch_${graph_scope}_not_overlap_safe" \
      "$PY" "$GRAPH_CHECK" "$workload" --candidate "$DIRECT_CANDIDATE" \
      --replays 5 --output "$OUTPUT_DIR/results/graph_direct_${workload}.json"
    run_one "graph_reuse_${workload}" graph_replay "$graph_topology" \
      "diagnostic_output_reuse_${graph_scope}_not_concurrency_safe" \
      "$PY" "$GRAPH_CHECK" "$workload" --candidate "$REUSE_CANDIDATE" \
      --replays 5 --output "$OUTPUT_DIR/results/graph_reuse_${workload}.json"
    run_one "graph_registry_${workload}" graph_replay "$graph_topology" \
      "diagnostic_registry_integration_${graph_scope}_not_ep8" \
      "$PY" "$GRAPH_CHECK" "$workload" --candidate "$REGISTRY_CANDIDATE" \
      --replays 5 --output "$OUTPUT_DIR/results/graph_registry_${workload}.json"
  fi
done

ep4_workloads=(
  ep4_deepep_ll_dispatch_decode_m16
  ep4_deepep_ll_combine_decode_m16
  ep4_deepep_ll_moe_region_decode_m16
  ep4_deepep_ll_dispatch_decode_m32
  ep4_deepep_ll_combine_decode_m32
  ep4_deepep_ll_moe_region_decode_m32
)
if [[ $deepep_available -eq 1 ]]; then
  for trial in 1 2 3; do
    for workload in "${ep4_workloads[@]}"; do
      ep4_scope=diagnostic_ep4_not_production
      if [[ "$workload" == *moe_region* ]]; then
        ep4_scope=diagnostic_ep4_lower_level_eager_no_overlap
      fi
      run_one "ep4_${workload}_trial${trial}" baseline ep4 "$ep4_scope" \
        "$RUNNER" "$workload" --warmup 3 --repeat 10 \
        --output "$OUTPUT_DIR/results/${workload}_trial${trial}.json"
    done
  done
else
  for trial in 1 2 3; do
    for workload in "${ep4_workloads[@]}"; do
      ep4_scope=diagnostic_ep4_not_production
      if [[ "$workload" == *moe_region* ]]; then
        ep4_scope=diagnostic_ep4_lower_level_eager_no_overlap
      fi
      record_skip "ep4_${workload}_trial${trial}" baseline ep4 "$ep4_scope" \
        "stock DeepEP overlay is unavailable: $STOCK_OVERLAY"
    done
  done
fi

for workload in "${handoff_workloads[@]}"; do
  run_one "nsys_${workload}" profile single_gpu_plan_catalog_shape \
    single_gpu_plan_catalog_handoff_not_current_sglang \
    nsys profile --trace=cuda,nvtx,osrt,nccl --cuda-event-trace=true \
    --sample=none --cpuctxsw=none --force-overwrite=true \
    --output "$OUTPUT_DIR/profiles/${workload}" \
    "$RUNNER" "$workload" --warmup 1 --repeat 3 \
    --output "$OUTPUT_DIR/results/nsys_${workload}.json"
  run_one "nsys_direct_${workload}" profile single_gpu_plan_catalog_shape \
    diagnostic_direct_launch_plan_catalog_not_overlap_safe \
    nsys profile --trace=cuda,nvtx,osrt,nccl --cuda-event-trace=true \
    --sample=none --cpuctxsw=none --force-overwrite=true \
    --output "$OUTPUT_DIR/profiles/direct_${workload}" \
    "$RUNNER" "$workload" --candidate "$DIRECT_CANDIDATE" \
    --warmup 1 --repeat 3 \
    --output "$OUTPUT_DIR/results/nsys_direct_${workload}.json"
  run_one "nsys_reuse_${workload}" profile single_gpu_plan_catalog_shape \
    diagnostic_output_reuse_plan_catalog_not_concurrency_safe \
    nsys profile --trace=cuda,nvtx,osrt,nccl --cuda-event-trace=true \
    --sample=none --cpuctxsw=none --force-overwrite=true \
    --output "$OUTPUT_DIR/profiles/reuse_${workload}" \
    "$RUNNER" "$workload" --candidate "$REUSE_CANDIDATE" \
    --warmup 1 --repeat 3 \
    --output "$OUTPUT_DIR/results/nsys_reuse_${workload}.json"
done

for workload in "${compute_region_workloads[@]}"; do
  run_one "nsys_${workload}" profile single_gpu_plan_catalog_shape \
    single_gpu_plan_catalog_compute_region_not_current_sglang \
    nsys profile --trace=cuda,nvtx,osrt,nccl --cuda-event-trace=true \
    --sample=none --cpuctxsw=none --force-overwrite=true \
    --output "$OUTPUT_DIR/profiles/${workload}" \
    "$RUNNER" "$workload" --warmup 1 --repeat 3 \
    --output "$OUTPUT_DIR/results/nsys_${workload}.json"
done

for workload in "${source_exact_handoff_workloads[@]}"; do
  run_one "nsys_${workload}" profile single_gpu_current_sglang_shape \
    single_gpu_current_sglang_handoff_component \
    nsys profile --trace=cuda,nvtx,osrt,nccl --cuda-event-trace=true \
    --sample=none --cpuctxsw=none --force-overwrite=true \
    --output "$OUTPUT_DIR/profiles/${workload}" \
    "$RUNNER" "$workload" --warmup 1 --repeat 3 \
    --output "$OUTPUT_DIR/results/nsys_${workload}.json"
  run_one "nsys_direct_${workload}" profile single_gpu_current_sglang_shape \
    diagnostic_direct_launch_current_sglang_not_overlap_safe \
    nsys profile --trace=cuda,nvtx,osrt,nccl --cuda-event-trace=true \
    --sample=none --cpuctxsw=none --force-overwrite=true \
    --output "$OUTPUT_DIR/profiles/direct_${workload}" \
    "$RUNNER" "$workload" --candidate "$DIRECT_CANDIDATE" \
    --warmup 1 --repeat 3 \
    --output "$OUTPUT_DIR/results/nsys_direct_${workload}.json"
  run_one "nsys_reuse_${workload}" profile single_gpu_current_sglang_shape \
    diagnostic_output_reuse_current_sglang_not_concurrency_safe \
    nsys profile --trace=cuda,nvtx,osrt,nccl --cuda-event-trace=true \
    --sample=none --cpuctxsw=none --force-overwrite=true \
    --output "$OUTPUT_DIR/profiles/reuse_${workload}" \
    "$RUNNER" "$workload" --candidate "$REUSE_CANDIDATE" \
    --warmup 1 --repeat 3 \
    --output "$OUTPUT_DIR/results/nsys_reuse_${workload}.json"
  run_one "nsys_registry_${workload}" profile single_gpu_current_sglang_shape \
    diagnostic_registry_integration_current_source_not_ep8 \
    nsys profile --trace=cuda,nvtx,osrt,nccl --cuda-event-trace=true \
    --sample=none --cpuctxsw=none --force-overwrite=true \
    --output "$OUTPUT_DIR/profiles/registry_${workload}" \
    "$RUNNER" "$workload" --candidate "$REGISTRY_CANDIDATE" \
    --warmup 1 --repeat 3 \
    --output "$OUTPUT_DIR/results/nsys_registry_${workload}.json"
done

for workload in "${source_exact_compute_region_workloads[@]}"; do
  run_one "nsys_${workload}" profile single_gpu_current_sglang_shape \
    single_gpu_current_sglang_compute_region_without_deepep \
    nsys profile --trace=cuda,nvtx,osrt,nccl --cuda-event-trace=true \
    --sample=none --cpuctxsw=none --force-overwrite=true \
    --output "$OUTPUT_DIR/profiles/${workload}" \
    "$RUNNER" "$workload" --warmup 1 --repeat 3 \
    --output "$OUTPUT_DIR/results/nsys_${workload}.json"
done


for workload in "${source_exact_handoff_workloads[@]}"; do
  run_one "nsys_graph_${workload}" graph_profile single_gpu_current_sglang_shape \
    single_gpu_current_sglang_graph_component_not_deepep \
    nsys profile --trace=cuda,nvtx,osrt --cuda-event-trace=true \
    --cuda-graph-trace=node --sample=none --cpuctxsw=none \
    --force-overwrite=true --output "$OUTPUT_DIR/profiles/graph_${workload}" \
    "$PY" "$GRAPH_CHECK" "$workload" --replays 5 \
    --output "$OUTPUT_DIR/results/nsys_graph_${workload}.json"
  run_one "nsys_graph_direct_${workload}" graph_profile single_gpu_current_sglang_shape \
    diagnostic_direct_launch_graph_not_overlap_safe \
    nsys profile --trace=cuda,nvtx,osrt --cuda-event-trace=true \
    --cuda-graph-trace=node --sample=none --cpuctxsw=none \
    --force-overwrite=true --output "$OUTPUT_DIR/profiles/graph_direct_${workload}" \
    "$PY" "$GRAPH_CHECK" "$workload" --candidate "$DIRECT_CANDIDATE" \
    --replays 5 --output "$OUTPUT_DIR/results/nsys_graph_direct_${workload}.json"
  run_one "nsys_graph_reuse_${workload}" graph_profile single_gpu_current_sglang_shape \
    diagnostic_output_reuse_graph_not_concurrency_safe \
    nsys profile --trace=cuda,nvtx,osrt --cuda-event-trace=true \
    --cuda-graph-trace=node --sample=none --cpuctxsw=none \
    --force-overwrite=true --output "$OUTPUT_DIR/profiles/graph_reuse_${workload}" \
    "$PY" "$GRAPH_CHECK" "$workload" --candidate "$REUSE_CANDIDATE" \
    --replays 5 --output "$OUTPUT_DIR/results/nsys_graph_reuse_${workload}.json"
done

if [[ $deepep_available -eq 1 ]]; then
  for workload in "${ep4_workloads[@]}"; do
    ep4_scope=diagnostic_ep4_not_production
    if [[ "$workload" == *moe_region* ]]; then
      ep4_scope=diagnostic_ep4_lower_level_eager_no_overlap
    fi
    run_one "nsys_${workload}" profile ep4 "$ep4_scope" \
      nsys profile --trace=cuda,nvtx,osrt,nccl --cuda-event-trace=true \
      --sample=none --cpuctxsw=none --force-overwrite=true \
      --output "$OUTPUT_DIR/profiles/${workload}" \
      "$RUNNER" "$workload" --warmup 1 --repeat 3 \
      --output "$OUTPUT_DIR/results/nsys_${workload}.json"
  done
else
  for workload in "${ep4_workloads[@]}"; do
    ep4_scope=diagnostic_ep4_not_production
    if [[ "$workload" == *moe_region* ]]; then
      ep4_scope=diagnostic_ep4_lower_level_eager_no_overlap
    fi
    record_skip "nsys_${workload}" profile ep4 "$ep4_scope" \
      "stock DeepEP overlay is unavailable: $STOCK_OVERLAY"
  done
fi

# Capture post-campaign clocks and thermal state before CPU-only report export.
run_one nvidia_smi_state_end teardown physical_4gpu_host \
  provenance_not_performance_evidence nvidia-smi \
  --query-gpu=index,uuid,name,pci.bus_id,pstate,clocks.current.sm,clocks.current.memory,power.draw,temperature.gpu \
  --format=csv

# Export text/CSV summaries from every completed report. These exports are
# diagnostic; the runner JSON remains the only source for latency claims.
mkdir -p "$OUTPUT_DIR/profiles/stats"
shopt -s nullglob
for report in "$OUTPUT_DIR"/profiles/*.nsys-rep; do
  base="$(basename "$report" .nsys-rep)"
  run_one "nsys_stats_${base}" profile_export recorded_report \
    profiler_summary_not_benchmark \
    nsys stats --force-export=true --force-overwrite=true \
    --report cuda_gpu_trace,cuda_gpu_kern_sum,cuda_api_sum,cuda_api_trace,cuda_kern_exec_trace,nvtx_gpu_proj_trace,nvtx_pushpop_trace \
    --format csv --output "$OUTPUT_DIR/profiles/stats/${base}" "$report"
done
shopt -u nullglob

{
  echo "failures=$failures"
  echo "skipped=$skipped"
  echo "manifest=$MANIFEST"
  echo "topology_policy=EP4 rows are diagnostics only; EP8 acceptance remains external"
} >"$SUMMARY"

reducer_status=0
"$PY" "$SUMMARIZER" "$OUTPUT_DIR" --strict \
  >"$OUTPUT_DIR/logs/campaign_summary.log" 2>&1 || reducer_status=$?

if [[ $failures -ne 0 || $reducer_status -ne 0 ]]; then
  echo "campaign completed with $failures failed and $skipped skipped commands; strict reducer exit=$reducer_status; see $MANIFEST" >&2
  exit 2
fi
echo "campaign completed successfully with $skipped skipped commands and a strict campaign summary: $OUTPUT_DIR"
