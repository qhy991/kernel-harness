#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/qinhaiyan/glm52-v2-goal-runs/worktrees/10-indexer-wq-b-decode/kernel-harness
SGLANG_ROOT=/home/qinhaiyan/glm52-v2-goal-runs/worktrees/10-indexer-wq-b-decode/sglang
PLAN_ROOT=/home/qinhaiyan/glm52-v2-goal-runs/plans
OLD_ROOT=/home/qinhaiyan/glm52-goal-runs
CACHE_ROOT=/home/qinhaiyan/glm52-v2-goal-runs/cache/10_indexer_wq_b_decode
OUT="${1:?usage: capture_a0_contract.sh OUTPUT_DIR}"
PY="${ROOT}/.venv/bin/python"

: "${CUDA_VISIBLE_DEVICES:?run only through with_flexible_gpu.sh}"
: "${DG_JIT_CACHE_DIR:?Task 10 DG_JIT_CACHE_DIR is required}"
: "${SGLANG_DG_CACHE_DIR:?Task 10 SGLANG_DG_CACHE_DIR is required}"
: "${TRITON_CACHE_DIR:?Task 10 TRITON_CACHE_DIR is required}"
: "${TORCH_EXTENSIONS_DIR:?Task 10 TORCH_EXTENSIONS_DIR is required}"
: "${CUDA_CACHE_PATH:?Task 10 CUDA_CACHE_PATH is required}"
: "${XDG_CACHE_HOME:?Task 10 XDG_CACHE_HOME is required}"

mkdir -p "${OUT}"

{
  git -C "${ROOT}" status --short --branch
  git -C "${ROOT}" rev-parse HEAD
  git -C "${ROOT}" merge-base HEAD a648060c502f2ebcdb2126af7ed6f33e49a46cc3
  git -C "${SGLANG_ROOT}" status --short --branch
  git -C "${SGLANG_ROOT}" rev-parse HEAD
  git -C "${SGLANG_ROOT}" merge-base HEAD 0a723222cf653758dcf5ad677453b226f1981444
} >"${OUT}/repository_identity.txt"

{
  nvidia-smi -L
  nvidia-smi \
    --query-gpu=index,uuid,name,driver_version,memory.total,compute_cap \
    --format=csv,noheader,nounits
  nvcc --version
  ncu --version
  nsys --version
  ninja --version
  "${ROOT}/.venv/bin/cmake" --version
  "${PY}" --version
} >"${OUT}/toolchain_and_gpu.txt" 2>&1

"${PY}" "${ROOT}/testbench/bin/check_env.py" >"${OUT}/check_env.txt" 2>&1
df -B1 / >"${OUT}/disk.txt"
du -sb "${CACHE_ROOT}" >"${OUT}/task_cache_size.txt"

env | LC_ALL=C sort | rg \
  '^(CUDA_VISIBLE_DEVICES|DG_JIT_CACHE_DIR|SGLANG_DG_CACHE_DIR|TRITON_CACHE_DIR|TORCH_EXTENSIONS_DIR|CUDA_CACHE_PATH|XDG_CACHE_HOME)=' \
  >"${OUT}/task_cache_environment.txt"

"${PY}" -c '
import hashlib
import importlib.metadata
import json
import pathlib
import sys

import deep_gemm
import torch
import triton

package = pathlib.Path(deep_gemm.__file__).resolve().parent
paths = [pathlib.Path(deep_gemm.__file__).resolve(), package / "_C.so"]
print(json.dumps({
    "python": sys.executable,
    "torch": torch.__version__,
    "torch_cuda": torch.version.cuda,
    "triton": triton.__version__,
    "sgl_deep_gemm_distribution": importlib.metadata.version("sgl-deep-gemm"),
    "deep_gemm_package": str(package),
    "files": [{
        "path": str(path),
        "size": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    } for path in paths],
}, indent=2, sort_keys=True))
' >"${OUT}/installed_module_identity.json"

{
  sed -n '1,90p' \
    "${SGLANG_ROOT}/third_party/DeepGEMM-GLM52/provenance/bootstrap.json"
  sed -n '1,12p' \
    "${SGLANG_ROOT}/third_party/DeepGEMM-GLM52/third-party/cutlass/README.md"
  git -C "/home/qinhaiyan/DeepGEMM-GLM52/third-party/cutlass" \
    describe --tags --always --dirty
  git -C "/home/qinhaiyan/DeepGEMM-GLM52/third-party/cutlass" \
    rev-parse HEAD
  sha256sum \
    "${SGLANG_ROOT}/third_party/DeepGEMM-GLM52/provenance/bootstrap.json" \
    "${SGLANG_ROOT}/third_party/DeepGEMM-GLM52/third-party/cutlass/README.md" \
    "${SGLANG_ROOT}/third_party/DeepGEMM-GLM52/third-party/cutlass/include/cutlass/cutlass.h"
} >"${OUT}/cutlass_identity.txt"

{
  checkpoint=/home/qinhaiyan/.cache/huggingface/hub/models--nvidia--GLM-5.2-NVFP4
  if [[ -e "${checkpoint}" ]]; then
    du -sh "${checkpoint}"
    find "${checkpoint}" -maxdepth 4 -printf '%y %s %p -> %l\n' | sort
  else
    printf 'missing: %s\n' "${checkpoint}"
  fi
} >"${OUT}/checkpoint_inventory.txt"

{
  nl -ba "${SGLANG_ROOT}/python/sglang/srt/models/deepseek_v4.py" \
    | sed -n '250,470p'
  nl -ba "${SGLANG_ROOT}/python/sglang/srt/models/deepseek_v4.py" \
    | sed -n '830,1110p'
  nl -ba "${SGLANG_ROOT}/python/sglang/srt/layers/attention/dsv4/indexer.py" \
    | sed -n '330,560p'
  nl -ba "${SGLANG_ROOT}/python/sglang/srt/layers/attention/dsv4/indexer.py" \
    | sed -n '790,1005p'
} >"${OUT}/production_model_and_indexer_route_source.txt"

{
  nl -ba "${SGLANG_ROOT}/python/sglang/srt/layers/glm52_opt/context.py" \
    | sed -n '1,145p'
  nl -ba "${SGLANG_ROOT}/python/sglang/srt/layers/quantization/fp8.py" \
    | sed -n '900,1030p'
  nl -ba "${SGLANG_ROOT}/python/sglang/srt/layers/quantization/fp8_utils.py" \
    | sed -n '760,880p'
  nl -ba "${SGLANG_ROOT}/python/sglang/kernels/ops/quantization/fp8_kernel.py" \
    | sed -n '1300,1420p'
  nl -ba "${SGLANG_ROOT}/python/sglang/srt/layers/glm52_opt/dispatch.py" \
    | sed -n '1,280p'
} >"${OUT}/packed_abi_dispatch_and_quantizer_source.txt"

sha256sum \
  "${ROOT}/serving_native/workloads.py" \
  "${ROOT}/serving_native/runner.py" \
  "${ROOT}/serving_native/contract_v2.py" \
  "${SGLANG_ROOT}/python/sglang/srt/models/deepseek_v4.py" \
  "${SGLANG_ROOT}/python/sglang/srt/layers/attention/dsv4/indexer.py" \
  "${SGLANG_ROOT}/python/sglang/srt/layers/quantization/fp8.py" \
  "${SGLANG_ROOT}/python/sglang/srt/layers/quantization/fp8_utils.py" \
  "${SGLANG_ROOT}/python/sglang/kernels/ops/quantization/fp8_kernel.py" \
  "${SGLANG_ROOT}/python/sglang/srt/layers/glm52_opt/context.py" \
  "${SGLANG_ROOT}/python/sglang/srt/layers/glm52_opt/dispatch.py" \
  >"${OUT}/current_source_sha256.txt"

sha256sum \
  "${PLAN_ROOT}/10_indexer_wq_b_decode.md" \
  "${PLAN_ROOT}/COMMON_RULES_V2.md" \
  "/home/qinhaiyan/glm52-v2-goal-runs/ENVIRONMENT_AUDIT.md" \
  "${PLAN_ROOT}/00_serving_native_v2_contract.md" \
  "${PLAN_ROOT}/03_attn_q_b_decode_1sm.md" \
  "/home/qinhaiyan/Kernel-Harness/goal_plans/glm52_production/COMMON_RULES.md" \
  "/home/qinhaiyan/Kernel-Harness/goal_plans/glm52_production/15_indexer_wq_b_decode/plan.md" \
  >"${OUT}/required_documents_sha256.txt"

find \
  "/home/qinhaiyan/Kernel-Harness/archive/codex-goal-ultra-xhigh/goals/15-indexer_wq_b_decode" \
  "${OLD_ROOT}/15-indexer_wq_b_decode" \
  -type f \
  \( -name 'FINAL_REPORT.md' -o -name 'paired_summary.json' -o \
     -name 'attempt_ledger.json' -o -name 'FALLBACK_POLICY.md' -o \
     -name 'EXTERNAL_VALIDATION_BLOCKER.md' -o -name 'paired_graph.json' -o \
     -name 'region_consumer_correctness.json' -o -name '*.ncu-rep' -o \
     -name '*.nsys-rep' \) \
  -print0 2>/dev/null \
  | sort -z \
  | xargs -0 -r sha256sum \
  >"${OUT}/historical_artifact_sha256.txt"

find "${OUT}" -maxdepth 1 -type f ! -name SHA256SUMS -print0 \
  | sort -z \
  | xargs -0 sha256sum >"${OUT}/SHA256SUMS"
