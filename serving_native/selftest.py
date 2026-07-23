"""GPU-free structural checks for the serving-native suite."""

from __future__ import annotations

import ast
import os
import sys
from pathlib import Path
from types import SimpleNamespace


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
    assert "indexer_score_prefill_m4096" in names
    assert "indexer_score_prefill_m4096_c256" in names
    assert "indexer_score_prefill_m4096_mixed" in names
    assert "tp4_indexer_score_prefill_m4096_c256_diagnostic" in names
    assert "indexer_complete_prefill_m4096" in names
    assert "indexer_complete_prefill_m4096_c256" in names
    assert "indexer_complete_prefill_m4096_mixed" in names
    assert "indexer_graph_split_prefill_m4096" in names
    assert "indexer_graph_split_prefill_m4096_c256" in names
    assert "indexer_graph_split_prefill_m4096_mixed" in names
    assert "indexer_dsa_prefill_m4096" in names
    assert "indexer_dsa_prefill_m4096_c256" in names
    assert "indexer_dsa_prefill_m4096_mixed" in names
    assert "linear_indexer_wq_b_decode_m32" in names
    assert "indexer_wk_weights_decode_m16" in names
    assert "dsa_trtllm_decode_m32" in names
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
    score_workloads = [
        workload
        for workload in WORKLOADS.values()
        if workload.family
        in (
            "indexer_score_prefill",
            "indexer_complete_prefill",
            "indexer_dsa_prefill",
            "indexer_graph_split_prefill",
        )
    ]
    assert len(score_workloads) == 13
    for workload in score_workloads:
        assert sum(workload.params["extend_lens"]) == 4096
        assert len(workload.params["extend_lens"]) == len(
            workload.params["seq_lens"]
        )
        assert workload.params["sparse_topk"] == 2048
        assert workload.params["page_size"] == 64
        assert workload.params["topk_transform"] == "paged"

    from serving_native.indexer_score_prefill import balanced_budget_bytes

    assert (
        balanced_budget_bytes(
            SimpleNamespace(
                stock_chunk_rows=[2921, 1175],
                q_offset=4096,
                stock_max_rows=2921,
                k_offset=262144,
            )
        )
        == 2048 * 262144 * 4
    )
    assert (
        balanced_budget_bytes(
            SimpleNamespace(
                stock_chunk_rows=[4096],
                q_offset=4096,
                stock_max_rows=4096,
                k_offset=65536,
            )
        )
        is None
    )

    from serving_native.candidates.indexer_score_balanced_mixed_bucket import (
        _enabled as mixed_bucket_enabled,
    )

    mixed_fixture = SimpleNamespace(
        q_offset=4096,
        k_offset=241664,
        batch_size=16,
        extend_lens=WORKLOADS[
            "indexer_score_prefill_m4096_mixed"
        ].params["extend_lens"],
        seq_lens=WORKLOADS[
            "indexer_score_prefill_m4096_mixed"
        ].params["seq_lens"],
        stock_chunk_rows=[3169, 927],
    )
    assert mixed_bucket_enabled(mixed_fixture)
    mixed_fixture.stock_chunk_rows = [2048, 2048]
    assert not mixed_bucket_enabled(mixed_fixture)

    import torch

    from serving_native.runner import Runtime, TaskResult, _compare

    reference_topk = TaskResult(
        {"topk_indices": torch.tensor([[3, 1, -1]], dtype=torch.int32)}
    )
    _compare(
        reference_topk,
        TaskResult(
            {"topk_indices": torch.tensor([[1, -1, 3]], dtype=torch.int32)}
        ),
    )
    try:
        _compare(
            reference_topk,
            TaskResult(
                {"topk_indices": torch.tensor([[1, -1, 4]], dtype=torch.int32)}
            ),
        )
    except AssertionError:
        pass
    else:
        raise AssertionError("indexer top-k set mismatch was not rejected")

    class _FakeCollectiveValue:
        def __init__(self, value):
            self.value = value

        def item(self):
            return self.value

    class _FakeDistributed:
        class ReduceOp:
            MIN = "min"

        def all_reduce(self, value, op, group):
            assert op == self.ReduceOp.MIN
            assert group == "device-group"
            value.value = 0

    fake_runtime = SimpleNamespace(
        rank=0,
        workload=SimpleNamespace(distributed=True),
        torch=SimpleNamespace(
            int32="int32",
            tensor=lambda values, device, dtype: _FakeCollectiveValue(values[0]),
            distributed=_FakeDistributed(),
        ),
        device="cuda:0",
        device_group="device-group",
    )
    try:
        Runtime.synchronize_stage_error(
            fake_runtime,
            "candidate correctness",
            None,
        )
    except AssertionError as exc:
        assert "at least one distributed rank" in str(exc)
    else:
        raise AssertionError("a remote distributed correctness error was not propagated")

    decode_ms = {16, 32}
    assert {
        workload.params["m"]
        for workload in WORKLOADS.values()
        if workload.family in ("packed_fp8_gemm", "bf16_linear")
    } == decode_ms
    assert {
        workload.params["batch"]
        for workload in WORKLOADS.values()
        if workload.family == "dsa_trtllm"
    } == decode_ms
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
            "def _get_topk_ragged(",
            "deep_gemm.fp8_mqa_logits(",
            "clean_logits=False",
            "k_only = not return_indices or (",
            "indexer._should_skip_logits_computation(forward_batch)",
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
