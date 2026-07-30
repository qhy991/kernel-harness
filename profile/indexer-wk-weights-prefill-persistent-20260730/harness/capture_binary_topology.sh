#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/qinhaiyan/glm52-v2-goal-runs/worktrees/13-indexer-wk-weights-prefill/kernel-harness
MANIFEST="${1:?usage: capture_binary_topology.sh MANIFEST OUTPUT_DIR}"
OUT="${2:?usage: capture_binary_topology.sh MANIFEST OUTPUT_DIR}"

: "${CUDA_VISIBLE_DEVICES:?run only through with_flexible_gpu.sh}"
test -s "${MANIFEST}"
MODULE="$(
  "${ROOT}/.venv/bin/python" -c \
    'import json,sys; print(json.load(open(sys.argv[1]))["shared_object"])' \
    "${MANIFEST}"
)"
test -s "${MODULE}"

mkdir -p "${OUT}"
cp "${MANIFEST}" "${OUT}/build_manifest.json"
cp "${MODULE}" "${OUT}/task13_cutlass.so"

cuobjdump --list-elf "${MODULE}" >"${OUT}/list_elf.txt" 2>&1
cuobjdump --list-ptx "${MODULE}" >"${OUT}/list_ptx.txt" 2>&1
cuobjdump --list-text "${MODULE}" >"${OUT}/list_text.txt" 2>&1
cuobjdump --dump-resource-usage "${MODULE}" \
  >"${OUT}/resource_usage.txt" 2>&1
cuobjdump --dump-sass "${MODULE}" >"${OUT}/sass.txt" 2>&1
cuobjdump --dump-ptx "${MODULE}" >"${OUT}/ptx.txt" 2>&1

(
  cd "${OUT}"
  cuobjdump --extract-elf all "${MODULE}" >extract_elf.log 2>&1
)
mapfile -d '' CUBINS < <(
  find "${OUT}" -maxdepth 1 -type f -name '*.cubin' -print0
)
if [[ "${#CUBINS[@]}" -ne 1 ]]; then
  echo "expected exactly one extracted cubin, got ${#CUBINS[@]}" >&2
  exit 2
fi
nvdisasm "${CUBINS[0]}" >"${OUT}/nvdisasm.txt" 2>&1

{
  rg -n \
    "UTCQMMA(\\.(1CTA|2CTA))?|UTCHMMA|UTMALDG|UTMASTG|UTCCP|UTMACCTL|UTCBAR|TMEM|LDL|STL|cluster" \
    "${OUT}/sass.txt" || true
} >"${OUT}/selected_sass_instructions.txt"
{
  rg -n \
    "tcgen05\\.mma\\.cta_group::[12]|tcgen05|clusterlaunchcontrol|cluster_dims|explicit_cluster" \
    "${OUT}/ptx.txt" || true
} >"${OUT}/selected_ptx_instructions.txt"
{
  rg -n \
    "EIATTR_CLUSTER_LAUNCH_CONTROL_USED|EIATTR_EXPLICIT_CLUSTER_DIM|EIATTR_REGCOUNT|EIATTR_MAX_THREADS" \
    "${OUT}/nvdisasm.txt" || true
} >"${OUT}/selected_nvinfo.txt"

sha256sum "${OUT}/task13_cutlass.so" "${CUBINS[0]}" \
  >"${OUT}/binary_sha256.txt"
find "${OUT}" -maxdepth 1 -type f ! -name SHA256SUMS -print0 \
  | sort -z \
  | xargs -0 sha256sum >"${OUT}/SHA256SUMS"
