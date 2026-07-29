#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/qinhaiyan/glm52-v2-goal-runs/worktrees/03-attn-q-b-decode-1sm/kernel-harness
SGLANG_ROOT=/home/qinhaiyan/glm52-v2-goal-runs/worktrees/03-attn-q-b-decode-1sm/sglang
PLAN_ROOT=/home/qinhaiyan/glm52-v2-goal-runs/plans
OLD_ROOT=/home/qinhaiyan/glm52-goal-runs
TASK14_ROOT="${OLD_ROOT}/14-attn_q_b_decode_packed/kernel-harness"
CACHE_ROOT=/home/qinhaiyan/glm52-v2-goal-runs/cache/03-attn_q_b_decode_1sm
OUT="${1:?usage: capture_a0_contract.sh OUTPUT_DIR}"
PY="${ROOT}/.venv/bin/python"

: "${CUDA_VISIBLE_DEVICES:?run only through with_flexible_gpu.sh}"
: "${DG_JIT_CACHE_DIR:?Task 03 DG_JIT_CACHE_DIR is required}"
: "${SGLANG_DG_CACHE_DIR:?Task 03 SGLANG_DG_CACHE_DIR is required}"
: "${TRITON_CACHE_DIR:?Task 03 TRITON_CACHE_DIR is required}"
: "${TORCH_EXTENSIONS_DIR:?Task 03 TORCH_EXTENSIONS_DIR is required}"
: "${CUDA_CACHE_PATH:?Task 03 CUDA_CACHE_PATH is required}"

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

df -B1 / >"${OUT}/disk.txt"
du -sb "${CACHE_ROOT}" >"${OUT}/task_cache_size.txt"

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
files = [pathlib.Path(deep_gemm.__file__).resolve(), package / "_C.so"]
payload = {
    "python": sys.executable,
    "torch": torch.__version__,
    "torch_cuda": torch.version.cuda,
    "triton": triton.__version__,
    "sgl_deep_gemm_distribution": importlib.metadata.version("sgl-deep-gemm"),
    "deep_gemm_package": str(package),
    "files": [
        {
            "path": str(path),
            "size": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        for path in files
    ],
}
print(json.dumps(payload, indent=2, sort_keys=True))
' >"${OUT}/installed_module_identity.json"

{
  nl -ba "${ROOT}/serving_native/workloads.py" | sed -n '95,145p'
  nl -ba "${SGLANG_ROOT}/python/sglang/srt/layers/glm52_opt/context.py" \
    | sed -n '1,120p'
  nl -ba "${SGLANG_ROOT}/python/sglang/srt/layers/quantization/fp8.py" \
    | sed -n '940,995p'
  nl -ba "${SGLANG_ROOT}/python/sglang/srt/layers/quantization/fp8_utils.py" \
    | sed -n '784,855p'
  nl -ba "${SGLANG_ROOT}/python/sglang/kernels/ops/quantization/fp8_kernel.py" \
    | sed -n '1335,1395p'
} >"${OUT}/q_b_identity_and_packed_abi_source.txt"

{
  nl -ba "${SGLANG_ROOT}/python/sglang/srt/models/glm4_moe_lite.py" \
    | sed -n '530,585p'
  nl -ba "${SGLANG_ROOT}/python/sglang/srt/models/glm4_moe_lite.py" \
    | sed -n '770,795p'
  nl -ba "${SGLANG_ROOT}/python/sglang/srt/models/deepseek_v2.py" \
    | sed -n '1553,1668p'
  nl -ba "${SGLANG_ROOT}/python/sglang/srt/models/deepseek_common/attention_forward_methods/forward_mla.py" \
    | sed -n '224,235p'
  nl -ba "${SGLANG_ROOT}/python/sglang/srt/models/deepseek_common/attention_forward_methods/forward_mla.py" \
    | sed -n '270,435p'
  nl -ba "${SGLANG_ROOT}/python/sglang/srt/models/deepseek_common/attention_forward_methods/forward_mla.py" \
    | sed -n '547,560p'
  nl -ba "${SGLANG_ROOT}/python/sglang/srt/layers/dp_attention.py" \
    | sed -n '254,270p'
} >"${OUT}/model_query_and_stream_route_source.txt"

{
  printf '%s\n' \
    "Current GLM-5.2 route conclusion:" \
    "- Glm4MoeLiteModel creates get_stream(\"alt\")." \
    "- Glm4MoeLiteDecoderLayer receives alt_stream but does not pass it to DeepseekV2AttentionMLA." \
    "- Therefore self_attn.alt_stream remains the constructor default None." \
    "- The generic q_b/indexer overlap branch is not reached for this model checkout." \
    "- q_b_proj, view [M,64,256], 192/64 split, and reached RoPE remain on the attention stream." \
    "- The synthetic apply trace separately proves the exact q_b projection ABI and graph nodes."
} >"${OUT}/model_stream_topology_conclusion.txt"

{
  sha256sum \
    "${ROOT}/serving_native/workloads.py" \
    "${ROOT}/serving_native/runner.py" \
    "${ROOT}/serving_native/contract_v2.py" \
    "${SGLANG_ROOT}/python/sglang/srt/models/glm4_moe_lite.py" \
    "${SGLANG_ROOT}/python/sglang/srt/models/deepseek_v2.py" \
    "${SGLANG_ROOT}/python/sglang/srt/models/deepseek_common/attention_forward_methods/forward_mla.py" \
    "${SGLANG_ROOT}/python/sglang/srt/layers/quantization/fp8.py" \
    "${SGLANG_ROOT}/python/sglang/srt/layers/quantization/fp8_utils.py" \
    "${SGLANG_ROOT}/python/sglang/kernels/ops/quantization/fp8_kernel.py" \
    "${SGLANG_ROOT}/python/sglang/srt/layers/glm52_opt/context.py" \
    "${SGLANG_ROOT}/python/sglang/srt/layers/glm52_opt/dispatch.py"
} >"${OUT}/current_source_sha256.txt"

{
  sed -n '1,90p' \
    "${SGLANG_ROOT}/third_party/DeepGEMM-GLM52/provenance/bootstrap.json"
  sed -n '1,12p' \
    "${SGLANG_ROOT}/third_party/DeepGEMM-GLM52/third-party/cutlass/README.md"
  sha256sum \
    "${SGLANG_ROOT}/third_party/DeepGEMM-GLM52/provenance/bootstrap.json" \
    "${SGLANG_ROOT}/third_party/DeepGEMM-GLM52/third-party/cutlass/README.md"
} >"${OUT}/cutlass_identity.txt"

{
  checkpoint=/home/qinhaiyan/.cache/huggingface/hub/models--nvidia--GLM-5.2-NVFP4
  du -sh "${checkpoint}"
  find "${checkpoint}" -maxdepth 4 -printf '%y %s %p -> %l\n' | sort
  printf '%s\n' \
    "Only config.json and generation_config.json are present; no checkpoint weight shards exist."
} >"${OUT}/checkpoint_inventory.txt"

{
  sha256sum \
    "${PLAN_ROOT}/03_attn_q_b_decode_1sm.md" \
    "${PLAN_ROOT}/COMMON_RULES_V2.md" \
    "/home/qinhaiyan/glm52-v2-goal-runs/ENVIRONMENT_AUDIT.md" \
    "${PLAN_ROOT}/00_serving_native_v2_contract.md" \
    "/home/qinhaiyan/Kernel-Harness/goal_plans/glm52_production/COMMON_RULES.md" \
    "/home/qinhaiyan/Kernel-Harness/archive/0720-Best-GLM-52/best/q_b_decode/SOURCE.md" \
    "/home/qinhaiyan/Kernel-Harness/archive/0720-Best-GLM-52/best/q_b_decode/results.md" \
    "/home/qinhaiyan/Kernel-Harness/archive/0720-Best-GLM-52/best/q_b_decode/attempt_dag.md" \
    "/home/qinhaiyan/Kernel-Harness/testbench/tasks/glm52/q_b_decode/problem.json" \
    "${PLAN_ROOT}/01_attn_fused_qkv_a_decode.md"
} >"${OUT}/required_documents_sha256.txt"

{
  git -C "${TASK14_ROOT}" rev-parse 93fc189
  for path in \
    serving_native/evidence/14_attn_q_b_decode_packed/REPORT.md \
    serving_native/evidence/14_attn_q_b_decode_packed/ATTEMPT_LEDGER.md \
    serving_native/evidence/14_attn_q_b_decode_packed/MAINTAINER_REVIEW.md \
    serving_native/evidence/14_attn_q_b_decode_packed/frozen_result_audit.txt \
    serving_native/evidence/14_attn_q_b_decode_packed/baseline_20260723c/reachability_runtime.json \
    serving_native/evidence/14_attn_q_b_decode_packed/packed_broadcast_v3_20260723a/production_graph.json \
    serving_native/evidence/14_attn_q_b_decode_packed/packed_broadcast_v3_20260723a/source_sha256.txt \
    serving_native/evidence/14_attn_q_b_decode_packed/packed_broadcast_v3_20260723a/ncu_runner/full_exact_m16.json \
    serving_native/evidence/14_attn_q_b_decode_packed/packed_broadcast_v3_20260723a/ncu_runner/full_exact_m32.json \
    serving_native/evidence/14_attn_q_b_decode_packed/packed_broadcast_v3_20260723a/ncu_runner/source_exact_m16.json \
    serving_native/evidence/14_attn_q_b_decode_packed/packed_broadcast_v3_20260723a/ncu_runner/source_exact_m32.json \
    serving_native/evidence/14_attn_q_b_decode_packed/packed_broadcast_v3_20260723a/nsys_runner/exact_m16.json \
    serving_native/evidence/14_attn_q_b_decode_packed/packed_broadcast_v3_20260723a/nsys_runner/exact_m32.json; do
    printf '%s %s\n' \
      "$(git -C "${TASK14_ROOT}" rev-parse "93fc189:${path}")" "${path}"
  done
} >"${OUT}/task14_committed_prior_evidence_blobs.txt"

for bucket_and_key in \
  "m16:kernel.sm100_fp8_fp4_gemm_1d1d.c7ec055b16cab8705130b74314604a68" \
  "m32:kernel.sm100_fp8_fp4_gemm_1d1d.48f794af82da2badbb8cbb7a62a5c198"; do
  bucket="${bucket_and_key%%:*}"
  key="${bucket_and_key#*:}"
  directory="${SGLANG_DG_CACHE_DIR}/cache/${key}"
  {
    printf 'bucket=%s\ncache_key=%s\n' "${bucket}" "${key}"
    sha256sum "${directory}/kernel.cu" "${directory}/kernel.cubin"
  } >>"${OUT}/selected_stock_jit_manifest.txt"
done

find "${OUT}" -maxdepth 1 -type f ! -name SHA256SUMS -print0 \
  | sort -z \
  | xargs -0 sha256sum >"${OUT}/SHA256SUMS"
