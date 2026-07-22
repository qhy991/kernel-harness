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

from serving_native.launch import parse_args as parse_launch_args
from serving_native.workloads import WORKLOADS, as_dict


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
    assert "moe_w13_grouped_decode_m16" in names
    assert "moe_w2_grouped_decode_m32" in names
    assert "deepep_normal_dispatch_prefill" in names
    assert "deepep_ll_combine_decode_m16" in names
    assert "deepep_ll_combine_decode_m32" in names
    assert "tp4_allreduce_decode_m16" in names
    assert "tp4_allreduce_decode_m32" in names
    assert "tp4_allgather_decode_m16" in names
    assert "dp_sumlen_gather_prefill" in names
    assert "tp4_dp_sumlen_gather_prefill" in names
    assert "ep4_deepep_ll_dispatch_decode_m16" in names
    assert "ep4_deepep_ll_combine_decode_m32" in names
    assert "ep4_deepep_normal_dispatch_prefill" in names
    assert not any("index_k_proj" in name for name in names)
    assert not any("moe_gate" in name or "moe_up" in name for name in names)

    for name, world_size, local_tokens in (
        ("dp_sumlen_gather_prefill", 8, 4096),
        ("tp4_dp_sumlen_gather_prefill", 4, 8192),
    ):
        workload = WORKLOADS[name]
        assert workload.family == "dp_sumlen_gather"
        assert workload.world_size == world_size
        assert workload.params["local_tokens"] == local_tokens
        assert workload.execution_mode == "eager_cuda_event"
        assert workload.dp_padding_mode == "SUM_LEN"
        assert "_dp_gather_via_all_reduce" in workload.source_symbol
        assert "_dp_gather_via_all_reduce" in workload.production_caller
        assert "self.mlp" in workload.production_consumer

    allgather_contracts = {
        "dp_allgather_prefill": (
            8,
            "prefill",
            4096,
            "eager_cuda_event",
            "MAX_LEN_ONLY_NON_DEFAULT_PREFILL",
            "torch.distributed NCCL",
        ),
        "dp_allgather_decode_m16": (
            8,
            "decode",
            16,
            "cuda_graph_replay",
            "MAX_LEN",
            "PyNCCL/NCCL",
        ),
        "dp_allgather_decode_m32": (
            8,
            "decode",
            32,
            "cuda_graph_replay",
            "MAX_LEN",
            "PyNCCL/NCCL",
        ),
        "tp4_allgather_prefill": (
            4,
            "prefill",
            8192,
            "eager_cuda_event",
            "MAX_LEN_ONLY_NON_DEFAULT_PREFILL",
            "torch.distributed NCCL",
        ),
        "tp4_allgather_decode_m16": (
            4,
            "decode",
            16,
            "cuda_graph_replay",
            "MAX_LEN",
            "PyNCCL/NCCL",
        ),
        "tp4_allgather_decode_m32": (
            4,
            "decode",
            32,
            "cuda_graph_replay",
            "MAX_LEN",
            "PyNCCL/NCCL",
        ),
    }
    assert {
        workload.name for workload in WORKLOADS.values() if workload.family == "allgather"
    } == set(allgather_contracts)
    for name, expected in allgather_contracts.items():
        workload = WORKLOADS[name]
        actual = (
            workload.world_size,
            workload.phase,
            workload.params["local_tokens"],
            workload.execution_mode,
            workload.dp_padding_mode,
        )
        assert actual == expected[:5], f"all-gather workload drift: {name}: {actual}"
        assert expected[5] in workload.expected_backend
        assert "_gather_hidden_states_and_residual" in workload.production_caller
        assert "dp_gather_replicate" in workload.production_caller
        assert "_dp_gather_via_all_gather" in workload.production_caller
        assert "self.mlp" in workload.production_consumer
        rendered = as_dict(workload)
        for field in (
            "execution_mode",
            "production_caller",
            "production_consumer",
            "dp_padding_mode",
            "expected_backend",
        ):
            assert rendered[field] == getattr(workload, field)

    dry_run_before = parse_launch_args(
        ["--dry-run", "tp4_allgather_decode_m16", "--candidate", "candidate.py"]
    )
    dry_run_after = parse_launch_args(
        ["tp4_allgather_decode_m16", "--candidate", "candidate.py", "--dry-run"]
    )
    assert dry_run_before.dry_run and dry_run_after.dry_run
    assert dry_run_before.task == dry_run_after.task == "tp4_allgather_decode_m16"
    assert dry_run_before.runner_args == dry_run_after.runner_args == [
        "--candidate",
        "candidate.py",
    ]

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

    sglang_root = Path(
        os.environ.get("SGLANG_ROOT", str(REPO_ROOT.parent / "sglang"))
    )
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
            "def graph_capture(",
            "pynccl_comm.change_state(enable=True)",
            "pynccl_comm.all_gather(output, input)",
            "torch.distributed.all_gather_into_tensor(",
        ),
        "python/sglang/srt/layers/dp_attention.py": (
            "return DpPaddingMode.SUM_LEN",
            "def _dp_gather_via_all_gather(",
            "get_tp_group().all_gather_into_tensor(global_tokens, local_tokens)",
            "def _dp_gather_via_all_reduce(",
        ),
        "python/sglang/srt/layers/communicator.py": (
            "def prepare_mlp(",
            "def _gather_hidden_states_and_residual(",
            "dp_gather_replicate(hidden_states, local_hidden_states, forward_batch)",
        ),
        "python/sglang/srt/models/deepseek_v2.py": (
            "self.layer_communicator.prepare_mlp(",
            "hidden_states = self.mlp(",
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

    runner_source = (HERE / "runner.py").read_text()
    for needle in (
        "with coordinator.graph_capture() as graph_capture_context:",
        "self.graph.replay()",
        "_poison_allgather_output(runtime, inputs)",
        "if observed is not output:",
        "_assert_allgather_rank_order(runtime, inputs, caller_output)",
        '"per_rank_ms"',
    ):
        assert needle in runner_source, f"runner all-gather contract drift: {needle}"
    candidate_source = (HERE / "candidates/allgather_torch.py").read_text()
    assert 'inputs["output"], inputs["local"]' in candidate_source
    assert "empty_like" not in candidate_source
    print(f"serving_native selftest OK: {len(WORKLOADS)} fixed workloads")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
