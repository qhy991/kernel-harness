#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
RUN_DIR="${ROOT}/profile/attn-o-decode-packed-baseline-20260723"
HARNESS="${RUN_DIR}/harness"
REPORTS="${RUN_DIR}/reports"
BENCH="${RUN_DIR}/benchmarks"
PY="${ROOT}/.venv/bin/python"
SGLANG_ROOT="/home/qinhaiyan/glm52-goal-runs/10-attn_o_decode_baseline/sglang"
SYNTH_TASK="${ROOT}/testbench/tasks/glm52/o_proj_decode"
ARCHIVE_CANDIDATE="${ROOT}/archive/0720-Best-GLM-52/best/o_proj_decode_hbm35/candidate"

export SGLANG_ROOT
export PYTHONPATH="${SGLANG_ROOT}/python:${ROOT}:${PYTHONPATH:-}"
export SGLANG_GLM52_ENV_FILE="${HARNESS}/empty_glm52.env"
export SGLANG_GLM52_OPT_HIT_FILE="${BENCH}/glm52_opt_hits.json"
export TORCH_CUDA_ARCH_LIST="10.0"

if [[ -e "${RUN_DIR}/bundle.complete" ]]; then
  echo "refusing to overwrite completed profile run: ${RUN_DIR}" >&2
  exit 3
fi

mkdir -p "${REPORTS}" "${BENCH}" "${HARNESS}/dg_cache"
date -u +%FT%TZ > "${RUN_DIR}/bundle.started"

{
  date -u +%FT%TZ
  git -C "${ROOT}" rev-parse HEAD
  git -C "${ROOT}" status --short
  git -C "${SGLANG_ROOT}" rev-parse HEAD
  git -C "${SGLANG_ROOT}" status --short
  "${PY}" -c 'import deep_gemm, pathlib, torch; print("deep_gemm", pathlib.Path(deep_gemm.__file__).resolve()); print("deep_gemm_version", (pathlib.Path(deep_gemm.__file__).with_name("VERSION")).read_text().strip()); print("torch", torch.__version__, "cuda", torch.version.cuda)'
  nvidia-smi --query-gpu=index,uuid,name,pci.bus_id,driver_version,temperature.gpu,pstate,clocks.current.sm,clocks.current.memory,power.draw --format=csv
  nvidia-smi topo -m
  nsys --version
  ncu --version
  nvcc --version
} > "${BENCH}/environment.txt" 2>&1

export SGLANG_DG_CACHE_DIR="${HARNESS}/dg_cache/paired"
for trial in 1 2 3; do
  for m in 16 32; do
    "${ROOT}/serving_native/run.sh" "linear_attn_o_decode_m${m}" \
      --candidate "${ROOT}/serving_native/candidates/reference.py" \
      --warmup 5 --repeat 30 \
      --output "${BENCH}/identity_m${m}_trial${trial}.json" \
      > "${BENCH}/identity_m${m}_trial${trial}.log" 2>&1
    "${ROOT}/serving_native/run.sh" "linear_attn_o_decode_m${m}" \
      --candidate "${HARNESS}/compiled_nk_candidate.py" \
      --warmup 5 --repeat 30 \
      --output "${BENCH}/compiled_nk_m${m}_trial${trial}.json" \
      > "${BENCH}/compiled_nk_m${m}_trial${trial}.log" 2>&1
  done
done

"${SYNTH_TASK}/run.sh" \
  --candidate "${HARNESS}/synthetic_reference.py" \
  > "${BENCH}/synthetic_identity.log" 2>&1 || test "$?" -eq 1
"${SYNTH_TASK}/run.sh" \
  --candidate "${ARCHIVE_CANDIDATE}" \
  > "${BENCH}/synthetic_packed_candidate.log" 2>&1

for m in 16 32; do
  SGLANG_DG_CACHE_DIR="${HARNESS}/dg_cache/components_m${m}" \
    "${PY}" "${HARNESS}/profile_driver.py" --m "${m}" \
    --components --warmup 10 --repeat 50 \
    --output "${BENCH}/components_m${m}.json" \
    > "${BENCH}/components_m${m}.log" 2>&1
  SGLANG_DG_CACHE_DIR="${HARNESS}/dg_cache/graph_m${m}" \
    "${PY}" "${HARNESS}/profile_driver.py" --m "${m}" \
    --graph-check --repeat 50 \
    --output "${BENCH}/graph_m${m}.json" \
    > "${BENCH}/graph_m${m}.log" 2>&1
done

for m in 16 32; do
  for variant in stock compiled_nk; do
    tag="${variant}_m${m}"
    SGLANG_DG_CACHE_DIR="${HARNESS}/dg_cache/nsys_${tag}" \
      nsys profile \
      --trace=cuda,nvtx,osrt \
      --sample=none \
      --cpuctxsw=none \
      --capture-range=cudaProfilerApi \
      --capture-range-end=stop \
      --force-overwrite=true \
      --output="${REPORTS}/nsys_${tag}" \
      "${PY}" "${HARNESS}/profile_driver.py" --m "${m}" \
      --variant "${variant}" --profile-repeats 10 --cuda-profiler-range \
      > "${REPORTS}/nsys_${tag}.log" 2>&1
  done
  for variant in layer_stock layer_candidate; do
    tag="${variant}_graph_m${m}"
    SGLANG_DG_CACHE_DIR="${HARNESS}/dg_cache/nsys_${tag}" \
      nsys profile \
      --trace=cuda,nvtx,osrt \
      --sample=none \
      --cpuctxsw=none \
      --capture-range=cudaProfilerApi \
      --capture-range-end=stop \
      --force-overwrite=true \
      --output="${REPORTS}/nsys_${tag}" \
      "${PY}" "${HARNESS}/profile_driver.py" --m "${m}" \
      --variant "${variant}" --graph-profile --profile-repeats 10 \
      --cuda-profiler-range \
      > "${REPORTS}/nsys_${tag}.log" 2>&1
  done
done

for m in 16 32; do
  for variant in stock compiled_nk; do
    tag="${variant}_m${m}"
    cache="${HARNESS}/dg_cache/ncu_${tag}"
    SGLANG_DG_CACHE_DIR="${cache}" \
      ncu --set full \
      --section PmSampling \
      --section PmSampling_WarpStates \
      --kernel-name "regex:sm100_fp8_fp4_gemm_1d1d" \
      --launch-skip 5 \
      --launch-count 1 \
      --force-overwrite \
      --export "${REPORTS}/full_${tag}" \
      "${PY}" "${HARNESS}/profile_driver.py" --m "${m}" \
      --variant "${variant}" --profile-repeats 1 \
      > "${REPORTS}/full_${tag}.log" 2>&1
    SGLANG_DG_CACHE_DIR="${cache}" \
      ncu --set source \
      --section SourceCounters \
      --kernel-name "regex:sm100_fp8_fp4_gemm_1d1d" \
      --launch-skip 5 \
      --launch-count 1 \
      --force-overwrite \
      --export "${REPORTS}/source_${tag}" \
      "${PY}" "${HARNESS}/profile_driver.py" --m "${m}" \
      --variant "${variant}" --profile-repeats 1 \
      > "${REPORTS}/source_${tag}.log" 2>&1
  done
done

{
  date -u +%FT%TZ
  nvidia-smi --query-gpu=index,uuid,name,temperature.gpu,pstate,clocks.current.sm,clocks.current.memory,power.draw --format=csv
} > "${BENCH}/environment_after.txt" 2>&1

date -u +%FT%TZ > "${RUN_DIR}/bundle.complete"
