#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/qinhaiyan/glm52-v2-goal-runs/worktrees/12-indexer-wq-b-prefill/kernel-harness
CACHE=/home/qinhaiyan/glm52-v2-goal-runs/cache/12-indexer_wq_b_prefill
BUILD_MANIFEST="${CACHE}/torch_extensions/task12_cutlass_b1/build_manifest.json"
OUT="${1:?usage: capture_b1_topology.sh OUTPUT_DIR}"

: "${CUDA_VISIBLE_DEVICES:?run only through with_flexible_gpu.sh}"
test -s "${BUILD_MANIFEST}"
MODULE="$(
  "${ROOT}/.venv/bin/python" -c \
    'import json,sys; print(json.load(open(sys.argv[1]))["module_path"])' \
    "${BUILD_MANIFEST}"
)"
test -s "${MODULE}"

mkdir -p "${OUT}"
cp "${BUILD_MANIFEST}" "${OUT}/build_manifest.json"
cp "${MODULE}" "${OUT}/task12_cutlass_b1.so"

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
CUBIN="$(
  find "${OUT}" -maxdepth 1 -type f -name '*.sm_100a.cubin' -print
)"
test -n "${CUBIN}"
test -s "${CUBIN}"
nvdisasm "${CUBIN}" >"${OUT}/nvdisasm.txt" 2>&1

{
  rg -n \
    "UTCQMMA\\.(1CTA|2CTA)|UTMALDG|UTMASTG|UTCCP|TMEM|\\b(LDL|STL)\\b" \
    "${OUT}/sass.txt" || true
} >"${OUT}/selected_sass_instructions.txt"
{
  rg -n \
    "tcgen05\\.mma\\.cta_group::[12]|tcgen05|mbarrier|cluster_dims|explicit_cluster" \
    "${OUT}/ptx.txt" || true
} >"${OUT}/selected_ptx_instructions.txt"

sha256sum \
  "${OUT}/task12_cutlass_b1.so" \
  "${CUBIN}" \
  >"${OUT}/binary_sha256.txt"
find "${OUT}" -maxdepth 1 -type f ! -name SHA256SUMS -print0 \
  | sort -z \
  | xargs -0 sha256sum >"${OUT}/SHA256SUMS"
