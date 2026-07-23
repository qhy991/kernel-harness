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
    assert "indexer_score_decode_m16" in names
    assert "indexer_score_decode_m32" in names
    assert "indexer_complete_decode_m16" in names
    assert "indexer_complete_decode_m32" in names
    assert "indexer_dsa_decode_m16" in names
    assert "indexer_dsa_decode_m32" in names
    assert "dsa_trtllm_decode_m32" in names
    assert "moe_w13_grouped_decode_m16" in names
    assert "moe_w2_grouped_decode_m32" in names
    assert "deepep_normal_dispatch_prefill" in names
    assert "deepep_ll_combine_decode_m16" in names
    assert "deepep_ll_combine_decode_m32" in names
    assert "tp4_allreduce_decode_m16" in names
    assert "tp4_allreduce_decode_m32" in names
    assert "tp4_indexer_dsa_decode_m16" in names
    assert "tp4_indexer_dsa_decode_m32" in names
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
        if workload.family
        in (
            "dsa_trtllm",
            "indexer_score_topk",
            "indexer_containing_region",
            "indexer_dsa_containing_region",
        )
    } == decode_ms
    for workload in WORKLOADS.values():
        if workload.family == "indexer_score_topk":
            assert workload.params["context"] == 8192
            assert workload.params["index_topk"] == 2048
            assert workload.params["page_size"] == 64
            assert workload.params["next_n"] == 1
            assert workload.params["score_backend"] == "deepgemm"
            assert workload.params["score_mode"] == "split"
            assert workload.params["clean_logits"] is False
        if workload.family in (
            "indexer_containing_region",
            "indexer_dsa_containing_region",
        ):
            assert workload.params["context"] == 8192
            assert workload.params["index_topk"] == 2048
            assert workload.params["page_size"] == 64
            assert workload.params["index_heads"] == 32
            assert workload.params["index_head_dim"] == 128
            if workload.world_size == 1:
                assert workload.params["production_topology"] == "TP8/DP8/EP8"
            else:
                assert workload.world_size == 4
                assert "diagnostic only" in workload.params["production_topology"]
            assert workload.params["include_dsa"] == (
                workload.family == "indexer_dsa_containing_region"
            )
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
            "def _fused_q_prepare_and_store(",
            "deepgemm_paged_mqa_logits_split(",
            "metadata.topk_transform(logits, self.index_topk)",
        ),
        "python/sglang/srt/layers/attention/dsa/paged_mqa_logits_backend.py": (
            'if value == "auto" or value == "deepgemm":',
            "return DSAPagedMQALogitsBackend.DEEPGEMM",
        ),
        "python/sglang/srt/layers/attention/dsa/dsa_topk_backend.py": (
            "_topk_transform_v2_paged(logits, lengths, topk, attn_metadata)",
            "topk_transform_512_v2(logits, lengths_i32, page_table, out, page_size, plan)",
        ),
        "python/sglang/srt/layers/attention/dsa_backend.py": (
            "trtllm_batch_decode_with_kv_cache_mla",
            'backend="trtllm-gen"',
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
