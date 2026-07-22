"""GPU-free structural checks for the serving-native suite."""

from __future__ import annotations

import ast
import os
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from serving_native.workloads import WORKLOADS


def main() -> int:
    assert len(WORKLOADS) == len(set(WORKLOADS))
    assert {workload.world_size for workload in WORKLOADS.values()} == {1, 4, 8}
    assert all(workload.params for workload in WORKLOADS.values())
    assert all(workload.source_symbol for workload in WORKLOADS.values())

    names = set(WORKLOADS)
    assert "linear_indexer_wq_b_decode_m16" in names
    assert "linear_indexer_wq_b_decode_m32" in names
    assert "indexer_wk_weights_decode_m16" in names
    assert "dsa_trtllm_decode_m32" in names
    assert "dsa_trtllm_prefill_m4096_ctx32768" in names
    assert "dsa_trtllm_prefill_m4096_ctx32768_rawpool" in names
    assert "dsa_backend_prefill_m4096_ctx32768_fixture" in names
    assert "dsa_trtllm_prefill_m4096_ctx32768_dp4_diag" in names
    assert "dsa_trtllm_prefill_m4096_ctx32768_trailing" in names
    assert "dsa_trtllm_prefill_m4096_8seq_ctx4096_each" in names
    assert "moe_w13_grouped_decode_m16" in names
    assert "moe_w2_grouped_decode_m32" in names
    assert "deepep_normal_dispatch_prefill" in names
    assert "deepep_ll_combine_decode_m16" in names
    assert "deepep_ll_combine_decode_m32" in names
    assert "tp4_allreduce_decode_m16" in names
    assert "tp4_allreduce_decode_m32" in names
    assert "tp4_allgather_decode_m16" in names
    assert "ep4_deepep_ll_dispatch_decode_m16" in names
    assert "ep4_deepep_ll_combine_decode_m32" in names
    assert "ep4_deepep_normal_dispatch_prefill" in names
    assert not any("index_k_proj" in name for name in names)
    assert not any("moe_gate" in name or "moe_up" in name for name in names)

    decode_ms = {16, 32}
    assert {
        workload.params["m"]
        for workload in WORKLOADS.values()
        if workload.family in ("packed_fp8_gemm", "bf16_linear")
    } == decode_ms
    assert {
        workload.params["batch"]
        for workload in WORKLOADS.values()
        if workload.family == "dsa_trtllm" and workload.phase == "decode"
    } == decode_ms
    dsa_prefill = WORKLOADS["dsa_trtllm_prefill_m4096_ctx32768"]
    assert dsa_prefill.phase == "prefill"
    assert dsa_prefill.world_size == 1
    assert dsa_prefill.params["local_tokens"] == 4096
    assert dsa_prefill.params["prefix_tokens"] == 28672
    assert dsa_prefill.params["context"] == 32768
    assert dsa_prefill.params["heads"] == 64
    assert dsa_prefill.params["head_dim"] == 576
    assert dsa_prefill.params["qk_nope_head_dim"] == 192
    assert dsa_prefill.params["kv_lora_rank"] == 512
    assert dsa_prefill.params["qk_rope_head_dim"] == 64
    assert dsa_prefill.params["sparse_topk"] == 2048
    assert dsa_prefill.params["page_size"] == 64
    assert dsa_prefill.params["workspace_bytes"] == 384 * 1024 * 1024
    assert dsa_prefill.params["execution_mode"] == "eager"
    assert dsa_prefill.params["context_parallel"] == 1
    dsa_prefill_rawpool = WORKLOADS["dsa_trtllm_prefill_m4096_ctx32768_rawpool"]
    assert dsa_prefill_rawpool.params["dummy_pages"] == 1
    assert dsa_prefill_rawpool.params["physical_token_offset"] == 64
    assert dsa_prefill_rawpool.params["physical_pages"] == 513
    assert {
        key: dsa_prefill_rawpool.params[key]
        for key in (
            "local_tokens",
            "prefix_tokens",
            "context",
            "heads",
            "head_dim",
            "sparse_topk",
            "page_size",
            "query_dtype",
            "kv_dtype",
            "output_dtype",
            "sequence_distribution",
        )
    } == {
        key: dsa_prefill.params[key]
        for key in (
            "local_tokens",
            "prefix_tokens",
            "context",
            "heads",
            "head_dim",
            "sparse_topk",
            "page_size",
            "query_dtype",
            "kv_dtype",
            "output_dtype",
            "sequence_distribution",
        )
    }
    dsa_backend_fixture = WORKLOADS["dsa_backend_prefill_m4096_ctx32768_fixture"]
    assert dsa_backend_fixture.source_symbol.endswith(
        "DeepseekSparseAttnBackend.forward_extend"
    )
    assert dsa_backend_fixture.params["fixture_scope"] == "backend_class_without_checkpoint"
    assert dsa_backend_fixture.params["kv_cache_dtype"] == "float8_e4m3fn"
    assert dsa_backend_fixture.params["qk_nope_head_dim"] == 192
    assert dsa_backend_fixture.params["qk_head_dim"] == 256
    dsa_prefill_dp4 = WORKLOADS["dsa_trtllm_prefill_m4096_ctx32768_dp4_diag"]
    assert dsa_prefill_dp4.world_size == 4
    assert dsa_prefill_dp4.params["attention_dp"] == 4
    assert dsa_prefill_dp4.params["production_deployment_world_size"] == 8
    assert dsa_prefill_dp4.params["physical_pages"] == 513
    assert {
        key: dsa_prefill_dp4.params[key]
        for key in (
            "local_tokens",
            "prefix_tokens",
            "context",
            "heads",
            "head_dim",
            "sparse_topk",
            "page_size",
            "query_dtype",
            "kv_dtype",
            "output_dtype",
            "sequence_distribution",
        )
    } == {
        key: dsa_prefill.params[key]
        for key in (
            "local_tokens",
            "prefix_tokens",
            "context",
            "heads",
            "head_dim",
            "sparse_topk",
            "page_size",
            "query_dtype",
            "kv_dtype",
            "output_dtype",
            "sequence_distribution",
        )
    }
    assert {
        workload.params["sequence_distribution"]
        for workload in WORKLOADS.values()
        if workload.family == "dsa_trtllm_prefill"
    } == {
        "single_sequence_final_chunk_scattered_topk",
        "single_sequence_final_chunk_trailing_topk",
        "eight_sequence_final_chunks_scattered_topk",
    }
    assert {
        workload.params["local_tokens"]
        for workload in WORKLOADS.values()
        if workload.family in ("deepep_ll_dispatch", "deepep_ll_combine")
    } == decode_ms
    for workload in WORKLOADS.values():
        if workload.family in ("moe_grouped_masked", "moe_swiglu_quant"):
            m = workload.params["decode_m"]
            assert m in decode_ms
            assert workload.params["expected_m"] == m // 4
            assert workload.params["valid_assignments"] == m * 8

    sglang_root = Path(os.environ.get("SGLANG_ROOT", "/home/qinhaiyan/sglang"))
    source_checks = {
        "python/sglang/kernels/ops/quantization/fp8_kernel.py": (
            "def w8a8_block_fp8_matmul_deepgemm",
        ),
        "python/sglang/srt/layers/attention/dsa/dsa_indexer.py": (
            "self.wq_b = ReplicatedLinear",
            "self.wk_weights_proj = ReplicatedLinear",
        ),
        "python/sglang/srt/layers/attention/dsa_backend.py": (
            "def forward_extend(",
            "is_prefill=True",
            "trtllm_batch_decode_with_kv_cache_mla",
            'backend="trtllm-gen"',
        ),
        "python/sglang/srt/arg_groups/overrides.py": (
            'default = "trtllm" if major >= 10 else "flashmla_kv"',
            'declared["dsa_prefill_backend"] = default',
        ),
        "python/sglang/srt/layers/moe/moe_runner/deep_gemm.py": (
            "def _varlen_deep_gemm_silu_mul_quant",
        ),
        "python/sglang/srt/layers/deep_gemm_wrapper/entrypoint.py": (
            "def grouped_gemm_nt_f8f8bf16_masked",
            "fp8_m_grouped_gemm_nt_masked",
        ),
        "python/sglang/srt/layers/moe/token_dispatcher/deepep.py": (
            "class DeepEPBuffer:",
            "DeepEPBuffer.get_deepep_buffer(",
            "buffer.dispatch(",
            "buffer.combine(",
            "buffer.low_latency_dispatch(",
            "buffer.low_latency_combine(",
        ),
        "python/sglang/srt/distributed/parallel_state.py": (
            "def all_gather_into_tensor",
            "def all_reduce",
        ),
    }
    for relative, needles in source_checks.items():
        source = (sglang_root / relative).read_text()
        for needle in needles:
            assert needle in source, f"production source contract drift: {relative}: {needle}"

    for path in HERE.glob("*.py"):
        ast.parse(path.read_text(), filename=str(path))
    for path in (HERE / "candidates").glob("*.py"):
        ast.parse(path.read_text(), filename=str(path))
    print(f"serving_native selftest OK: {len(WORKLOADS)} fixed workloads")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
