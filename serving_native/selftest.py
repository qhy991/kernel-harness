"""GPU-free structural checks for the serving-native suite."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from serving_native.workloads import WORKLOADS
from serving_native.runner import _finish_deepep_event


def main() -> int:
    class FakeEvent:
        def __init__(self, has_inner_event: bool) -> None:
            self.event = object() if has_inner_event else None
            self.waits = 0

        def current_stream_wait(self) -> None:
            self.waits += 1

    synchronous_event = FakeEvent(has_inner_event=False)
    _finish_deepep_event(synchronous_event, async_finish=False)
    assert synchronous_event.waits == 0
    asynchronous_event = FakeEvent(has_inner_event=True)
    _finish_deepep_event(asynchronous_event, async_finish=True)
    assert asynchronous_event.waits == 1
    try:
        _finish_deepep_event(synchronous_event, async_finish=True)
    except RuntimeError:
        pass
    else:
        raise AssertionError("missing DeepEP asynchronous event must fail closed")

    assert len(WORKLOADS) == len(set(WORKLOADS))
    assert {workload.world_size for workload in WORKLOADS.values()} == {1, 4, 8}
    assert all(workload.params for workload in WORKLOADS.values())
    assert all(workload.source_symbol for workload in WORKLOADS.values())

    names = set(WORKLOADS)
    assert "linear_indexer_wq_b_decode_m16" in names
    assert "linear_indexer_wq_b_decode_m32" in names
    assert "indexer_wk_weights_decode_m16" in names
    assert "dsa_trtllm_decode_m32" in names
    assert "moe_w13_grouped_decode_m16" in names
    assert "moe_w2_grouped_decode_m32" in names
    assert "moe_w13_grouped_prefill_m4096" in names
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

    w13_prefill = WORKLOADS["moe_w13_grouped_prefill_m4096"]
    assert w13_prefill.family == "moe_grouped_contig"
    assert w13_prefill.phase == "prefill"
    assert w13_prefill.world_size == 1
    assert w13_prefill.params["local_prefill_tokens"] == 4096
    assert w13_prefill.params["production_world_size"] == 8
    assert w13_prefill.params["total_experts"] == 256
    assert w13_prefill.params["experts_per_rank"] == 32
    assert w13_prefill.params["topk"] == 8
    assert w13_prefill.params["expert_alignment"] == 128
    assert w13_prefill.params["k"] == 6144
    assert w13_prefill.params["n"] == 4096
    assert w13_prefill.params["valid_tokens"] == sum(w13_prefill.params["raw_m"])
    assert w13_prefill.params["expected_m_per_expert"] == 1024
    assert w13_prefill.params["capture_status"].endswith("not_live")
    assert len(w13_prefill.params["aligned_m"]) == 32
    assert sum(w13_prefill.params["aligned_m"]) == w13_prefill.params["all_tokens"]
    assert all(value % 128 == 0 for value in w13_prefill.params["aligned_m"])
    aligned_start = 0
    psum_ends = []
    for raw, aligned in zip(
        w13_prefill.params["raw_m"], w13_prefill.params["aligned_m"]
    ):
        psum_ends.append(aligned_start + raw)
        aligned_start += aligned
    assert all(
        previous <= current
        for previous, current in zip(psum_ends, psum_ends[1:])
    )
    assert psum_ends[-1] <= w13_prefill.params["all_tokens"]

    fixture_path = REPO_ROOT / w13_prefill.params["fixture"]
    fixture = json.loads(fixture_path.read_text())
    assert w13_prefill.params["fixture_sha256"] == hashlib.sha256(
        fixture_path.read_bytes()
    ).hexdigest()
    assert fixture["production_validation_required"] is True
    assert len(fixture["rank_raw_m"]) == 8
    assert len(fixture["rank_aligned_m"]) == 8
    assert sum(sum(row) for row in fixture["rank_raw_m"]) == 32768 * 8
    for raw_row, aligned_row in zip(
        fixture["rank_raw_m"], fixture["rank_aligned_m"]
    ):
        assert len(raw_row) == len(aligned_row) == 32
        assert aligned_row == [((value + 127) // 128) * 128 for value in raw_row]
    assert fixture["selected_rank"] == max(
        range(8), key=lambda rank: sum(fixture["rank_aligned_m"][rank])
    )

    default_sglang_root = REPO_ROOT.parent / "sglang"
    sglang_root = Path(os.environ.get("SGLANG_ROOT", default_sglang_root))
    source_checks = {
        "python/sglang/kernels/ops/quantization/fp8_kernel.py": (
            "def w8a8_block_fp8_matmul_deepgemm",
        ),
        "python/sglang/srt/layers/attention/dsa/dsa_indexer.py": (
            "self.wq_b = ReplicatedLinear",
            "self.wk_weights_proj = ReplicatedLinear",
        ),
        "python/sglang/srt/layers/attention/dsa_backend.py": (
            "trtllm_batch_decode_with_kv_cache_mla",
            'backend="trtllm-gen"',
        ),
        "python/sglang/srt/layers/moe/moe_runner/deep_gemm.py": (
            "def _varlen_deep_gemm_silu_mul_quant",
            "def pre_permute_deepep_normal_to_deep_gemm",
            "use_masked_gemm=False",
            "grouped_gemm_nt_f8f8bf16_contig(",
        ),
        "python/sglang/srt/layers/deep_gemm_wrapper/entrypoint.py": (
            "def grouped_gemm_nt_f8f8bf16_masked",
            "fp8_m_grouped_gemm_nt_masked",
            "def grouped_gemm_nt_f8f8bf16_contig",
            "m_grouped_fp8_gemm_nt_contiguous",
        ),
        "python/sglang/srt/layers/moe/token_dispatcher/deepep.py": (
            "class DeepEPBuffer:",
            "DeepEPBuffer.get_deepep_buffer(",
            "buffer.dispatch(",
            "buffer.combine(",
            "buffer.low_latency_dispatch(",
            "buffer.low_latency_combine(",
        ),
        "python/sglang/kernels/ops/moe/ep_moe_kernels.py": (
            "BLOCK_E = 128  # token num of per expert is aligned to 128",
            "tl.store(expert_start_loc + offset_cumsum, cumsum",
            "tl.atomic_add(\n                    expert_start_loc + expert_id, 1",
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

    deep_gemm_runner = (
        sglang_root / "python/sglang/srt/layers/moe/moe_runner/deep_gemm.py"
    ).read_text()
    w13_block = deep_gemm_runner.split("gateup_output = torch.empty", 1)[1].split(
        "dispose_tensor(hidden_states)", 1
    )[0]
    assert "grouped_gemm_nt_f8f8bf16_contig(" in w13_block
    assert "w13_weight_fp8" in w13_block
    assert "m_indices" in w13_block

    psum_candidate = (HERE / "candidates/_moe_w13_contig_psum.py").read_text()
    for needle in (
        "grouped_gemm_nt_f8f8bf16_contig(",
        "def prepare_psum(",
        '"fallback": False',
        "use_psum_layout=True",
        "ensure_zero_padding=metadata",
        "expected_m_for_psum_layout=",
        'runtime.deep_gemm_config["mk_alignment"]',
    ):
        assert needle in psum_candidate

    for candidate_name in (
        "moe_w13_contig_psum.py",
        "moe_w13_contig_psum_expected_none.py",
        "moe_w13_contig_psum_zero_padding.py",
        "moe_w13_contig_psum_mnk.py",
    ):
        candidate_source = (HERE / "candidates" / candidate_name).read_text()
        assert "def prepare(inputs, runtime):" in candidate_source
        assert "prepare_psum(inputs, runtime, METADATA)" in candidate_source

    for path in HERE.glob("*.py"):
        ast.parse(path.read_text(), filename=str(path))
    for path in (HERE / "candidates").glob("*.py"):
        ast.parse(path.read_text(), filename=str(path))
    print(f"serving_native selftest OK: {len(WORKLOADS)} fixed workloads")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
