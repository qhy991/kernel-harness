#!/usr/bin/env bash
set -euo pipefail

KH_ROOT=/home/qinhaiyan/glm52-goal-runs/04-dsa_decode_score_path/kernel-harness
SGLANG_ROOT_ISOLATED=/home/qinhaiyan/glm52-goal-runs/04-dsa_decode_score_path/sglang
RUN_DIR="$KH_ROOT/profile/dsa-flashmla-score-page64-b200-20260722"
ATTEMPT_ID="${GOAL04_ATTEMPT_ID:-page64-001}"
if [[ ! "$ATTEMPT_ID" =~ ^[a-z0-9][a-z0-9._-]*$ ]]; then
  echo "invalid GOAL04_ATTEMPT_ID: $ATTEMPT_ID" >&2
  exit 64
fi
ATTEMPT_DIR="$RUN_DIR/attempts/$ATTEMPT_ID"
BUILD_DIR="$RUN_DIR/build"
ARTIFACT="$RUN_DIR/artifacts/flashmla_goal04_page64_ops.so"
PY="$KH_ROOT/.venv/bin/python"
SGL_KERNEL_ROOT="$SGLANG_ROOT_ISOLATED/sgl-kernel"
FLASHMLA_ROOT="$SGLANG_ROOT_ISOLATED/third_party/FlashMLA-goal04"
SOURCE_COMMIT=5fa2b1f63aa74a72f2db0e3797ee0ffa867d38cd

export SGLANG_ROOT="$SGLANG_ROOT_ISOLATED"
export SGLANG_GLM52_OPT=0
export PYTHONPATH="$SGLANG_ROOT/python:$KH_ROOT:${PYTHONPATH:-}"

if [[ "${CUDA_VISIBLE_DEVICES:-}" != "0" && "${CUDA_VISIBLE_DEVICES:-}" != "1" && "${CUDA_VISIBLE_DEVICES:-}" != "2" && "${CUDA_VISIBLE_DEVICES:-}" != "3" ]]; then
  echo "run_candidate_campaign.sh requires one GPU selected by with_flexible_gpu.sh" >&2
  exit 64
fi
if [[ -e "$ATTEMPT_DIR/analysis/campaign.complete" ]]; then
  echo "refusing to overwrite completed candidate campaign" >&2
  exit 64
fi
if [[ -e "$ATTEMPT_DIR/analysis/identity_before.json" ]]; then
  echo "refusing to resume partial candidate campaign; choose a new GOAL04_ATTEMPT_ID" >&2
  exit 64
fi
if [[ "$(git -C "$FLASHMLA_ROOT" rev-parse HEAD)" != "$SOURCE_COMMIT" ]]; then
  echo "FlashMLA source commit mismatch" >&2
  git -C "$FLASHMLA_ROOT" rev-parse HEAD >&2
  exit 64
fi

mkdir -p "$ATTEMPT_DIR/analysis" "$ATTEMPT_DIR/reports" "$RUN_DIR/artifacts" "$RUN_DIR/source"

if [[ ! -e "$ARTIFACT" ]]; then
  "$KH_ROOT/.venv/bin/cmake" \
    -S "$SGL_KERNEL_ROOT" \
    -B "$BUILD_DIR" \
    -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH="$KH_ROOT/.venv/lib/python3.12/site-packages/torch/share/cmake" \
    -DPython_EXECUTABLE="$PY" \
    -DPython3_EXECUTABLE="$PY" \
    -DSKBUILD_SABI_COMPONENT=Development.SABIModule \
    -DSKBUILD_SABI_VERSION=3.10 \
    -DFETCHCONTENT_SOURCE_DIR_REPO-FLASHMLA="$FLASHMLA_ROOT" \
    -DENABLE_BELOW_SM90=OFF \
    -DSGL_KERNEL_ENABLE_FA3=OFF \
    -DSGL_KERNEL_COMPILE_THREADS=4 \
    "-DCMAKE_CUDA_FLAGS=-lineinfo -Xptxas=-v" \
    '-DCMAKE_CXX_FLAGS=-DSGL_FLASHMLA_TORCH_LIBRARY=sgl_kernel_goal04_page64 -DSGL_FLASHMLA_EXTENSION_NAME=flashmla_goal04_page64_ops' \
    > "$ATTEMPT_DIR/analysis/cmake_configure.stdout.txt" \
    2> "$ATTEMPT_DIR/analysis/cmake_configure.stderr.txt"
  "$KH_ROOT/.venv/bin/cmake" --build "$BUILD_DIR" --target flashmla_ops -j 4 \
    > "$ATTEMPT_DIR/analysis/cmake_build.stdout.txt" \
    2> "$ATTEMPT_DIR/analysis/cmake_build.stderr.txt"
  cp "$BUILD_DIR/flashmla_ops.abi3.so" "$ARTIFACT"
fi

sha256sum "$ARTIFACT" > "$ATTEMPT_DIR/analysis/candidate_artifact.sha256"
cuobjdump --dump-resource-usage "$ARTIFACT" \
  > "$ATTEMPT_DIR/analysis/candidate_resource_usage.txt"
git -C "$FLASHMLA_ROOT" format-patch -1 --stdout \
  > "$RUN_DIR/source/0001-page64-flattened-coordinate.patch"

"$PY" "$RUN_DIR/../dsa-flashmla-score-stock-b200-20260722/harness/collect_identity.py" \
  --output "$ATTEMPT_DIR/analysis/identity_before.json" \
  > "$ATTEMPT_DIR/analysis/identity_before.stdout.txt"
"$PY" "$KH_ROOT/testbench/bin/check_env.py" \
  > "$ATTEMPT_DIR/analysis/check_env.stdout.txt"
"$PY" "$KH_ROOT/serving_native/selftest.py" \
  > "$ATTEMPT_DIR/analysis/selftest.stdout.txt"

CANDIDATE="$RUN_DIR/candidate.py"
GRAPH_COMPARE="$KH_ROOT/profile/dsa-flashmla-score-stock-b200-20260722/harness/graph_compare.py"
PROFILE_DRIVER="$RUN_DIR/harness/profile_candidate.py"

for m in 16 32; do
  task="dsa_flashmla_kv_decode_m${m}"
  for run in 1 2 3; do
    "$KH_ROOT/serving_native/run.sh" "$task" \
      --candidate "$CANDIDATE" \
      --warmup 10 --repeat 100 \
      --output "$ATTEMPT_DIR/analysis/paired_m${m}_run${run}.json" \
      > "$ATTEMPT_DIR/analysis/paired_m${m}_run${run}.stdout.txt"
    "$PY" "$GRAPH_COMPARE" \
      --task "$task" \
      --candidate "$CANDIDATE" \
      --repeat 100 \
      --output "$ATTEMPT_DIR/analysis/graph_m${m}_run${run}.json" \
      > "$ATTEMPT_DIR/analysis/graph_m${m}_run${run}.stdout.txt"
  done

  "$PY" "$RUN_DIR/harness/validate_candidate.py" \
    --task "$task" \
    --output "$ATTEMPT_DIR/analysis/candidate_validation_m${m}.json" \
    > "$ATTEMPT_DIR/analysis/candidate_validation_m${m}.stdout.txt"

  nsys profile \
    --force-overwrite=false \
    --trace=cuda,nvtx,osrt \
    --cuda-graph-trace=node \
    --capture-range=cudaProfilerApi \
    --capture-range-end=stop \
    --output "$ATTEMPT_DIR/reports/nsys_m${m}" \
    "$PY" "$PROFILE_DRIVER" \
      --task "$task" --candidate "$CANDIDATE" --warmup 5 --iterations 20 \
      --output "$ATTEMPT_DIR/analysis/reachability_m${m}.json" \
    > "$ATTEMPT_DIR/analysis/nsys_m${m}.stdout.txt" \
    2> "$ATTEMPT_DIR/analysis/nsys_m${m}.stderr.txt"

  ncu --profile-from-start off --target-processes all \
    --set full --section PmSampling --section PmSampling_WarpStates \
    -k "regex:flash_fwd_splitkv_mla_fp8_sparse_kernel" -c 1 \
    -o "$ATTEMPT_DIR/reports/ncu_main_full_m${m}" \
    "$PY" "$PROFILE_DRIVER" \
      --task "$task" --candidate "$CANDIDATE" --warmup 5 --iterations 1 \
      --output "$ATTEMPT_DIR/analysis/ncu_main_full_driver_m${m}.json" \
    > "$ATTEMPT_DIR/analysis/ncu_main_full_m${m}.stdout.txt" \
    2> "$ATTEMPT_DIR/analysis/ncu_main_full_m${m}.stderr.txt"

  ncu --profile-from-start off --target-processes all \
    --section SourceCounters \
    -k "regex:flash_fwd_splitkv_mla_fp8_sparse_kernel" -c 1 \
    -o "$ATTEMPT_DIR/reports/ncu_main_source_m${m}" \
    "$PY" "$PROFILE_DRIVER" \
      --task "$task" --candidate "$CANDIDATE" --warmup 5 --iterations 1 \
      --output "$ATTEMPT_DIR/analysis/ncu_main_source_driver_m${m}.json" \
    > "$ATTEMPT_DIR/analysis/ncu_main_source_m${m}.stdout.txt" \
    2> "$ATTEMPT_DIR/analysis/ncu_main_source_m${m}.stderr.txt"

  ncu --profile-from-start off --target-processes all \
    --set full --section PmSampling --section PmSampling_WarpStates \
    -k "regex:flash_fwd_mla_combine_kernel" -c 1 \
    -o "$ATTEMPT_DIR/reports/ncu_combine_full_m${m}" \
    "$PY" "$PROFILE_DRIVER" \
      --task "$task" --candidate "$CANDIDATE" --warmup 5 --iterations 1 \
      --output "$ATTEMPT_DIR/analysis/ncu_combine_full_driver_m${m}.json" \
    > "$ATTEMPT_DIR/analysis/ncu_combine_full_m${m}.stdout.txt" \
    2> "$ATTEMPT_DIR/analysis/ncu_combine_full_m${m}.stderr.txt"
done

"$PY" "$RUN_DIR/../dsa-flashmla-score-stock-b200-20260722/harness/collect_identity.py" \
  --output "$ATTEMPT_DIR/analysis/identity_after.json" \
  > "$ATTEMPT_DIR/analysis/identity_after.stdout.txt"
touch "$ATTEMPT_DIR/analysis/campaign.complete"
