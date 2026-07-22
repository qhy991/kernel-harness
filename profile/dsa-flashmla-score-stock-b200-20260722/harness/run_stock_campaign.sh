#!/usr/bin/env bash
set -euo pipefail

KH_ROOT=/home/qinhaiyan/glm52-goal-runs/04-dsa_decode_score_path/kernel-harness
SGLANG_ISOLATED=/home/qinhaiyan/glm52-goal-runs/04-dsa_decode_score_path/sglang
RUN_DIR="$KH_ROOT/profile/dsa-flashmla-score-stock-b200-20260722"
ATTEMPT_ID="${GOAL04_ATTEMPT_ID:-stock-001}"
if [[ ! "$ATTEMPT_ID" =~ ^[a-z0-9][a-z0-9._-]*$ ]]; then
  echo "invalid GOAL04_ATTEMPT_ID: $ATTEMPT_ID" >&2
  exit 64
fi
ATTEMPT_DIR="$RUN_DIR/attempts/$ATTEMPT_ID"
PY="$KH_ROOT/.venv/bin/python"

export SGLANG_ROOT="$SGLANG_ISOLATED"
export SGLANG_GLM52_OPT=0
export PYTHONPATH="$SGLANG_ROOT/python:$KH_ROOT:${PYTHONPATH:-}"

if [[ "${CUDA_VISIBLE_DEVICES:-}" != "0" && "${CUDA_VISIBLE_DEVICES:-}" != "1" && "${CUDA_VISIBLE_DEVICES:-}" != "2" && "${CUDA_VISIBLE_DEVICES:-}" != "3" ]]; then
  echo "run_stock_campaign.sh requires one GPU selected by with_flexible_gpu.sh" >&2
  exit 64
fi
if [[ -e "$ATTEMPT_DIR/analysis/campaign.complete" ]]; then
  echo "refusing to overwrite completed stock campaign" >&2
  exit 64
fi
if [[ -e "$ATTEMPT_DIR/analysis/identity_before.json" ]]; then
  echo "refusing to resume a partial campaign; choose a new GOAL04_ATTEMPT_ID" >&2
  exit 64
fi

mkdir -p "$ATTEMPT_DIR/analysis" "$ATTEMPT_DIR/reports"

"$PY" "$RUN_DIR/harness/collect_identity.py" \
  --output "$ATTEMPT_DIR/analysis/identity_before.json" \
  > "$ATTEMPT_DIR/analysis/identity_before.stdout.txt"
"$PY" "$KH_ROOT/testbench/bin/check_env.py" \
  > "$ATTEMPT_DIR/analysis/check_env.stdout.txt"
"$PY" "$KH_ROOT/serving_native/selftest.py" \
  > "$ATTEMPT_DIR/analysis/selftest.stdout.txt"

for m in 16 32; do
  task="dsa_flashmla_kv_decode_m${m}"
  for run in 1 2 3; do
    "$KH_ROOT/serving_native/run.sh" "$task" \
      --candidate "$KH_ROOT/serving_native/candidates/reference.py" \
      --warmup 10 --repeat 100 \
      --output "$ATTEMPT_DIR/analysis/eager_identity_m${m}_run${run}.json" \
      > "$ATTEMPT_DIR/analysis/eager_identity_m${m}_run${run}.stdout.txt"
    "$PY" "$RUN_DIR/harness/graph_compare.py" \
      --task "$task" \
      --candidate "$KH_ROOT/serving_native/candidates/reference.py" \
      --repeat 100 \
      --output "$ATTEMPT_DIR/analysis/graph_identity_m${m}_run${run}.json" \
      > "$ATTEMPT_DIR/analysis/graph_identity_m${m}_run${run}.stdout.txt"
  done
  "$PY" "$RUN_DIR/harness/validate_runtime.py" \
    --task "$task" \
    --output "$ATTEMPT_DIR/analysis/runtime_validation_m${m}.json" \
    > "$ATTEMPT_DIR/analysis/runtime_validation_m${m}.stdout.txt"

  nsys profile \
    --force-overwrite=false \
    --trace=cuda,nvtx,osrt \
    --cuda-graph-trace=node \
    --capture-range=cudaProfilerApi \
    --capture-range-end=stop \
    --output "$ATTEMPT_DIR/reports/nsys_m${m}" \
    "$PY" "$RUN_DIR/harness/profile_driver.py" \
      --task "$task" --warmup 5 --iterations 20 \
      --output "$ATTEMPT_DIR/analysis/reachability_m${m}.json" \
    > "$ATTEMPT_DIR/analysis/nsys_m${m}.stdout.txt" \
    2> "$ATTEMPT_DIR/analysis/nsys_m${m}.stderr.txt"

  ncu --profile-from-start off --target-processes all \
    --set full --section PmSampling --section PmSampling_WarpStates \
    -k "regex:flash_fwd_splitkv_mla_fp8_sparse_kernel" -c 1 \
    -o "$ATTEMPT_DIR/reports/ncu_main_full_m${m}" \
    "$PY" "$RUN_DIR/harness/profile_driver.py" \
      --task "$task" --warmup 5 --iterations 1 \
      --output "$ATTEMPT_DIR/analysis/ncu_main_full_driver_m${m}.json" \
    > "$ATTEMPT_DIR/analysis/ncu_main_full_m${m}.stdout.txt" \
    2> "$ATTEMPT_DIR/analysis/ncu_main_full_m${m}.stderr.txt"

  ncu --profile-from-start off --target-processes all \
    --section SourceCounters \
    -k "regex:flash_fwd_splitkv_mla_fp8_sparse_kernel" -c 1 \
    -o "$ATTEMPT_DIR/reports/ncu_main_source_m${m}" \
    "$PY" "$RUN_DIR/harness/profile_driver.py" \
      --task "$task" --warmup 5 --iterations 1 \
      --output "$ATTEMPT_DIR/analysis/ncu_main_source_driver_m${m}.json" \
    > "$ATTEMPT_DIR/analysis/ncu_main_source_m${m}.stdout.txt" \
    2> "$ATTEMPT_DIR/analysis/ncu_main_source_m${m}.stderr.txt"

  ncu --profile-from-start off --target-processes all \
    --set full --section PmSampling --section PmSampling_WarpStates \
    -k "regex:flash_fwd_mla_combine_kernel" -c 1 \
    -o "$ATTEMPT_DIR/reports/ncu_combine_full_m${m}" \
    "$PY" "$RUN_DIR/harness/profile_driver.py" \
      --task "$task" --warmup 5 --iterations 1 \
      --output "$ATTEMPT_DIR/analysis/ncu_combine_full_driver_m${m}.json" \
    > "$ATTEMPT_DIR/analysis/ncu_combine_full_m${m}.stdout.txt" \
    2> "$ATTEMPT_DIR/analysis/ncu_combine_full_m${m}.stderr.txt"
done

"$PY" "$RUN_DIR/harness/collect_identity.py" \
  --output "$ATTEMPT_DIR/analysis/identity_after.json" \
  > "$ATTEMPT_DIR/analysis/identity_after.stdout.txt"
touch "$ATTEMPT_DIR/analysis/campaign.complete"
