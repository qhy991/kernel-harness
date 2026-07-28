#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
SGLANG_ROOT="$(cd "${ROOT}/../sglang" && pwd)"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${KERNEL_HARNESS_PYTHON:-/home/qinhaiyan/Kernel-Harness/.venv/bin/python}"
EXPECTED_CACHE="/home/qinhaiyan/glm52-v2-goal-runs/cache/27-attn_o_decode_direct_nk"
EXPECTED_SGLANG_SHA="f49d21dc6cf1a459eb7b5a76552be6ac3953726b"
EXPECTED_NVCC_SHA256="02afd6a20bd29fae33bf278fa847a4e9711db25afec4a1bf648be81a3b210af0"
ATTEMPT_SENTINEL="${EXPECTED_CACHE}/locks/gpu-bundle-v6-attempt-consumed"
OUT="$(realpath -m "${1:?usage: run_gpu_bundle.sh OUTPUT_DIRECTORY}")"
BUNDLE_CACHE="${OUT}/cache"
COMPLETE_MARKER="${OUT}.COMPLETE"
COMPLETE_MARKER_TMP="${OUT}.COMPLETE.tmp"
BUNDLE_OWNED=0

if [[ ! -x "${PY}" ]]; then
  echo "KERNEL_HARNESS_PYTHON is not executable: ${PY}" >&2
  exit 3
fi
if [[ "${PY}" != "/home/qinhaiyan/Kernel-Harness/.venv/bin/python" ]]; then
  echo "KERNEL_HARNESS_PYTHON must use the canonical raw path: ${PY}" >&2
  exit 3
fi
case "${OUT}" in
  "${EXPECTED_CACHE}/evidence/"*) ;;
  *)
    echo "output must be a new directory under ${EXPECTED_CACHE}/evidence" >&2
    exit 3
    ;;
esac
if [[ ! "$(basename "${OUT}")" =~ ^gpu-bundle-20260728-v6-[0-9a-f]{12}-[0-9]{8}T[0-9]{6}Z$ ]]; then
  echo "output basename does not satisfy the unique Task-27 v6 contract" >&2
  exit 3
fi
if [[ -e "${OUT}" || -e "${COMPLETE_MARKER}" || -e "${COMPLETE_MARKER_TMP}" ]]; then
  echo "refusing to reuse an existing evidence path or marker: ${OUT}" >&2
  exit 3
fi
if [[ -e "${ATTEMPT_SENTINEL}" ]]; then
  echo "the single Task-27 v6 owned attempt has already been consumed" >&2
  exit 78
fi
if [[ "${TASK27_CACHE:-}" != "${EXPECTED_CACHE}" ]]; then
  echo "TASK27_CACHE does not match the exact task cache" >&2
  exit 3
fi
if [[ "${TASK27_OUT:-}" != "${OUT}" ]]; then
  echo "TASK27_OUT does not match the exact output argument" >&2
  exit 3
fi

finalize_read_only() {
  local status=$?
  trap - EXIT
  if (( BUNDLE_OWNED == 1 )) && [[ -d "${OUT}" ]]; then
    if ! chmod -R a-w "${OUT}"; then
      echo "failed to finalize evidence read-only: ${OUT}" >&2
      if (( status == 0 )); then
        status=77
      fi
    fi
  fi
  if (( status == 0 )); then
    if (( BUNDLE_OWNED != 1 )); then
      echo "successful process does not own the evidence bundle" >&2
      status=77
    elif [[ ! -f "${COMPLETE_MARKER_TMP}" ]]; then
      echo "validated completion marker was not staged" >&2
      status=77
    elif ! mv -T "${COMPLETE_MARKER_TMP}" "${COMPLETE_MARKER}"; then
      echo "failed to publish the completion marker" >&2
      status=77
    fi
  elif (( BUNDLE_OWNED == 1 )) && [[ -e "${COMPLETE_MARKER_TMP}" ]]; then
    chmod a-w "${COMPLETE_MARKER_TMP}" || true
  fi
  exit "${status}"
}

mkdir -p "${EXPECTED_CACHE}/locks"
exec 9> "${EXPECTED_CACHE}/locks/gpu-bundle.lock"
if ! flock -n 9; then
  echo "another Task-27 evidence bundle is active" >&2
  exit 75
fi
trap finalize_read_only EXIT

check_disk() {
  local available_kb
  available_kb="$(df -Pk / | awk 'NR == 2 {print $4}')"
  if (( available_kb < 8 * 1024 * 1024 )); then
    echo "resource gate: root free space is below 8 GiB" >&2
    exit 76
  fi
  df -h /
}

for variable in SGLANG_DG_CACHE_DIR DG_JIT_CACHE_DIR; do
  value="${!variable:-}"
  if [[ "${value}" != "${BUNDLE_CACHE}/deepgemm" ]]; then
    echo "${variable} is not the fresh bundle-local DeepGEMM cache: ${value}" >&2
    exit 3
  fi
done
if [[ "${TRITON_CACHE_DIR:-}" != "${BUNDLE_CACHE}/triton" ]]; then
  echo "TRITON_CACHE_DIR is not the fresh bundle-local cache" >&2
  exit 3
fi
if [[ "${TORCH_EXTENSIONS_DIR:-}" != "${BUNDLE_CACHE}/torch_extensions" ]]; then
  echo "TORCH_EXTENSIONS_DIR is not the fresh bundle-local cache" >&2
  exit 3
fi
if [[ "$(readlink -f /usr/local/cuda)" != "/usr/local/cuda-13.2" ]]; then
  echo "canonical CUDA_HOME does not resolve to CUDA 13.2" >&2
  exit 3
fi
if [[ "$(sha256sum /usr/local/cuda/bin/nvcc | awk '{print $1}')" != "${EXPECTED_NVCC_SHA256}" ]]; then
  echo "canonical nvcc hash mismatch" >&2
  exit 3
fi
if ! /usr/local/cuda/bin/nvcc --version | grep -Fq "release 13.2, V13.2.78"; then
  echo "canonical nvcc version mismatch" >&2
  exit 3
fi

if [[ -n "$(git -C "${ROOT}" status --porcelain)" ]]; then
  echo "kernel-harness must be clean before audited GPU evidence" >&2
  exit 3
fi
if [[ -n "$(git -C "${SGLANG_ROOT}" status --porcelain)" ]]; then
  echo "sglang must be clean before audited GPU evidence" >&2
  exit 3
fi
if [[ "$(git -C "${SGLANG_ROOT}" rev-parse HEAD)" != "${EXPECTED_SGLANG_SHA}" ]]; then
  echo "sglang HEAD is not the exact audited graph-only implementation" >&2
  exit 3
fi

check_disk
if ! mkdir "${ATTEMPT_SENTINEL}"; then
  echo "the single Task-27 v6 owned attempt was consumed concurrently" >&2
  exit 78
fi
{
  printf 'task27-v6-attempt-consumed\n'
  printf 'output=%s\n' "${OUT}"
  printf 'kernel_harness_head=%s\n' "$(git -C "${ROOT}" rev-parse HEAD)"
  printf 'sglang_head=%s\n' "$(git -C "${SGLANG_ROOT}" rev-parse HEAD)"
} > "${ATTEMPT_SENTINEL}/attempt.txt"
chmod -R a-w "${ATTEMPT_SENTINEL}"

mkdir "${OUT}"
BUNDLE_OWNED=1
mkdir -p \
  "${OUT}/logs" \
  "${OUT}/audits" \
  "${BUNDLE_CACHE}/deepgemm" \
  "${BUNDLE_CACHE}/triton" \
  "${BUNDLE_CACHE}/torch_extensions"
export KERNEL_HARNESS_PYTHON="${PY}"
export SGLANG_ROOT
export PYTHONPATH="${SGLANG_ROOT}/python:${ROOT}:${PYTHONPATH:-}"
export SGLANG_ENABLE_JIT_DEEPGEMM=1
export SGLANG_JIT_DEEPGEMM_PRECOMPILE=0
export SGLANG_GLM52_OPT=0
export SGLANG_OPT_GLM52_ATTN_O_DECODE_DIRECT_NK=0
export SGLANG_GLM52_ENV_FILE="${HERE}/empty_glm52.env"
export CUDA_HOME=/usr/local/cuda
unset CUDA_PATH
export DG_JIT_CPP_STANDARD=20
export DG_JIT_DEBUG=0
export DG_JIT_PTXAS_VERBOSE=0
export DG_JIT_PTXAS_CHECK=0
export DG_JIT_WITH_LINEINFO=0
export DG_JIT_USE_NVRTC=0
export SGL_DG_USE_NVRTC=0
export DG_JIT_NVCC_COMPILER=/usr/local/cuda/bin/nvcc
export DG_JIT_DUMP_ASM=0
export DG_JIT_DUMP_PTX=0
export DG_JIT_DUMP_SASS=0
export DG_JIT_PRINT_COMPILER_COMMAND=0

{
  date -u +"%Y-%m-%dT%H:%M:%SZ"
  git -C "${ROOT}" rev-parse HEAD
  git -C "${SGLANG_ROOT}" rev-parse HEAD
  env | sort | sed -n \
    '/^CUDA_VISIBLE_DEVICES=/p;
     /^DG_JIT_CACHE_DIR=/p;
     /^SGLANG_DG_CACHE_DIR=/p;
     /^TRITON_CACHE_DIR=/p;
     /^TORCH_EXTENSIONS_DIR=/p;
     /^SGLANG_ENABLE_JIT_DEEPGEMM=/p;
     /^SGLANG_JIT_DEEPGEMM_PRECOMPILE=/p;
     /^SGLANG_GLM52_OPT=/p;
     /^SGLANG_OPT_GLM52_ATTN_O_DECODE_DIRECT_NK=/p;
     /^SGLANG_GLM52_ENV_FILE=/p;
     /^CUDA_HOME=/p;
     /^CUDA_PATH=/p;
     /^DG_JIT_CPP_STANDARD=/p;
     /^DG_JIT_DEBUG=/p;
     /^DG_JIT_PTXAS_VERBOSE=/p;
     /^DG_JIT_PTXAS_CHECK=/p;
     /^DG_JIT_WITH_LINEINFO=/p;
     /^DG_JIT_USE_NVRTC=/p;
     /^SGL_DG_USE_NVRTC=/p;
     /^DG_JIT_NVCC_COMPILER=/p;
     /^DG_JIT_DUMP_ASM=/p;
     /^DG_JIT_DUMP_PTX=/p;
     /^DG_JIT_DUMP_SASS=/p;
     /^DG_JIT_PRINT_COMPILER_COMMAND=/p'
  nvidia-smi --query-gpu=index,uuid,name,clocks.sm,clocks.mem,pstate \
    --format=csv,noheader
  df -h /
} > "${OUT}/environment.txt"

check_disk
"${PY}" "${HERE}/runtime_contract_audit.py" \
  --output "${OUT}/runtime_contract.json" \
  > "${OUT}/logs/runtime_contract.log" 2>&1

verify_frozen_cache() {
  local label="$1"
  "${PY}" "${HERE}/verify_frozen_cache.py" "${OUT}" \
    --label "${label}" >> "${OUT}/cache_checks.jsonl"
}

verify_frozen_cache post_runtime

run_one() {
  local boundary="$1"
  local m="$2"
  local mode="$3"
  local task candidate execution output
  check_disk
  if [[ "${boundary}" == "leaf" ]]; then
    task="linear_attn_o_decode_m${m}"
    candidate="${HERE}/compiled_nk_leaf_candidate.py"
  elif [[ "${mode}" == "eager" ]]; then
    task="linear_attn_o_apply_decode_m${m}"
    candidate="${ROOT}/serving_native/candidates/reference.py"
  else
    task="linear_attn_o_apply_decode_m${m}"
    candidate="${HERE}/compiled_nk_apply_candidate.py"
  fi
  if [[ "${mode}" == "graph" ]]; then
    execution="cuda_graph"
  else
    execution="eager"
  fi
  output="${OUT}/${boundary}_m${m}_${mode}.json"
  "${ROOT}/serving_native/run.sh" "${task}" \
    --candidate "${candidate}" \
    --execution-mode "${execution}" \
    --warmup 5 \
    --repeat 20 \
    --series 3 \
    --output "${output}" \
    > "${OUT}/logs/${boundary}_m${m}_${mode}.log" 2>&1
  "${PY}" "${ROOT}/serving_native/audit_result.py" \
    "${output}" --json \
    > "${OUT}/audits/${boundary}_m${m}_${mode}.json"
  verify_frozen_cache "after_${boundary}_m${m}_${mode}"
}

for m in 16 32; do
  run_one leaf "${m}" eager
  run_one apply "${m}" eager
  run_one leaf "${m}" graph
  run_one apply "${m}" graph
done

verify_frozen_cache final

"${PY}" "${HERE}/write_bundle_manifest.py" "${OUT}" \
  --output "${OUT}/manifest.json" \
  > "${OUT}/logs/manifest.log" 2>&1

"${PY}" "${HERE}/analyze_bundle.py" "${OUT}" \
  --output "${OUT}/summary.json" \
  > "${OUT}/logs/analyze.log" 2>&1

{
  printf 'task27-v6-complete\n'
  sha256sum "${OUT}/manifest.json" "${OUT}/summary.json"
} > "${COMPLETE_MARKER_TMP}"
if [[ "$(wc -l < "${COMPLETE_MARKER_TMP}")" -ne 3 ]] \
  || [[ "$(sed -n '1p' "${COMPLETE_MARKER_TMP}")" != "task27-v6-complete" ]]; then
  echo "completion marker does not satisfy the exact three-line contract" >&2
  exit 3
fi
tail -n +2 "${COMPLETE_MARKER_TMP}" | sha256sum --check --strict -
chmod a-w "${COMPLETE_MARKER_TMP}"
