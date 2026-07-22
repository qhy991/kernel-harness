"""GPU-free structural checks for the serving-native suite."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from serving_native.workloads import WORKLOADS


def main() -> int:
    assert len(WORKLOADS) == 39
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
    assert "tp4_allreduce_prefill" in names
    assert "tp4_allgather_decode_m16" in names
    assert "ep4_deepep_ll_dispatch_decode_m16" in names
    assert "ep4_deepep_ll_combine_decode_m32" in names
    assert "ep4_deepep_normal_dispatch_prefill" in names
    assert not any("index_k_proj" in name for name in names)
    assert not any("moe_gate" in name or "moe_up" in name for name in names)

    allreduce_contracts = {
        "tp4_allreduce_decode_m16": ("decode", 16, 196608),
        "tp4_allreduce_decode_m32": ("decode", 32, 393216),
        "tp4_allreduce_prefill": ("prefill", 8192, 100663296),
    }
    for name, (phase, local_tokens, message_bytes) in allreduce_contracts.items():
        workload = WORKLOADS[name]
        assert workload.family == "allreduce"
        assert workload.phase == phase
        assert workload.world_size == 4
        assert workload.source_symbol.endswith("GroupCoordinator.all_reduce")
        assert workload.params == {
            "local_tokens": local_tokens,
            "hidden": 6144,
            "dtype": "bfloat16",
        }
        assert local_tokens * 6144 * 2 == message_bytes
        assert "Standalone" in workload.notes and "diagnostic" in workload.notes

    world_size = 4
    for row in (0, 1, 16, 126, 127, 8191):
        for column in (0, 1, 6143):
            row_mod, column_mod = row % 127, column % 127
            hashed = (37 * row_mod + 17 * column_mod + 13 * row_mod * column_mod) % 127
            bases = [((hashed + shift) % 127) - 63 for shift in (0, 31)]
            assert bases[0] != bases[1]
            for base in bases:
                sources = [
                    base + 2 * rank - (world_size - 1) for rank in range(world_size)
                ]
                assert max(abs(value) for value in sources) <= 66
                for subset_mask in range(1, 1 << world_size):
                    partial = sum(
                        value
                        for rank, value in enumerate(sources)
                        if subset_mask & (1 << rank)
                    )
                    if subset_mask == (1 << world_size) - 1:
                        assert abs(partial) <= 252
                    else:
                        assert abs(partial) <= 198
                assert sum(sources) == world_size * base
                assert abs(world_size * base) <= 252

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

    sibling_sglang = REPO_ROOT.parent / "sglang"
    default_sglang = (
        sibling_sglang
        if (sibling_sglang / "python" / "sglang").is_dir()
        else Path("/home/qinhaiyan/sglang")
    )
    sglang_root = Path(os.environ.get("SGLANG_ROOT", str(default_sglang)))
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
            "def graph_capture",
            "outplace_all_reduce_method",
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

    outplace_candidate = (
        HERE / "candidates" / "allreduce_torch_outplace.py"
    ).read_text()
    assert 'output = inputs["local"].clone()' in outplace_candidate
    assert "torch.distributed.all_reduce(output" in outplace_candidate
    assert "return output" in outplace_candidate

    generic_runner = (HERE / "runner.py").read_text()
    assert 'choices=("eager", "cuda_graph")' not in generic_runner
    assert '"raw_samples"' not in generic_runner
    assert '"paired_measurements": None' in generic_runner
    assert '"metric": "rank_max_cuda_event_ms"' in generic_runner
    assert '"sample_index": index' in generic_runner

    allreduce_runner = (HERE / "tp_allreduce_runner.py").read_text()
    for needle in (
        "ALLREDUCE_TASKS =",
        "row_positions",
        "column_positions",
        ".remainder_(127)",
        ".mul(37)",
        ".mul(17)",
        ".mul_(13)",
        "rank_term = 2 * self.rank - (self.world_size - 1)",
        "establish_default_to_execution_readiness",
        "runtime.cpu_barrier()",
        "runtime.align_scheduled_start()",
        '"scheduled_start_arrival_ns_by_rank"',
        '"scheduled_start_target_ns_by_rank"',
        '"rank_start_alignment"',
        "collective_end.record",
        "ready_end.record",
        "torch.neg(output, out=runtime.consumer)",
        "variant=index % 2",
        "in-stream readiness probe",
        '"collective_only"',
        '"ready_region"',
        '"correctness"',
        '"gate"',
        '"disposition"',
        "MappingProxyType(inputs)",
        "candidate_guard_snapshot",
        "manifest_sha256",
        "excluded_generated_files",
        "all_gather_object",
        "nvtx.range_push",
        "if runtime.rank == 0:",
        "get_all_reduce_trace_failure_counts",
        "cuda_graph requires --stream nondefault",
    ):
        assert needle in allreduce_runner, f"AllReduce runner contract drift: {needle}"
    assert "runtime.barrier()" not in allreduce_runner
    invoke_source = allreduce_runner.split("def _invoke(", 1)[1].split(
        "def _capture_callable(", 1
    )[0]
    invoke_order = (
        'runtime.prepare_for_call(inputs, variant)',
        'start = torch.cuda.Event(enable_timing=True)',
        'runtime.execution_stream.synchronize()',
        ') = runtime.align_scheduled_start()',
        'start_record_before_ns = time.perf_counter_ns()',
        'start.record(runtime.execution_stream)',
        'start_record_after_ns = time.perf_counter_ns()',
        'result = _normalize_result(fn())',
    )
    invoke_positions = [invoke_source.index(needle) for needle in invoke_order]
    assert invoke_positions == sorted(invoke_positions), invoke_order
    capture_source = allreduce_runner.split("def _capture_callable(", 1)[1].split(
        "def _sample_summary(", 1
    )[0]
    capture_order = (
        'runtime.prepare_for_call(inputs, variant)',
        'runtime.execution_stream.synchronize()',
        'runtime.cpu_barrier()',
        'graph = torch.cuda.CUDAGraph()',
    )
    capture_positions = [capture_source.index(needle) for needle in capture_order]
    assert capture_positions == sorted(capture_positions), capture_order

    launch_source = (HERE / "launch.py").read_text()
    assert "parse_known_args" in launch_source
    assert "TP4_ALLREDUCE_TASKS =" in launch_source
    assert "if workload.name in TP4_ALLREDUCE_TASKS" in launch_source

    def launch_dry_run(*args: str) -> str:
        completed = subprocess.run(
            [sys.executable, str(HERE / "launch.py"), *args],
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert "--dry-run" not in completed.stdout
        return completed.stdout

    exact_dry_run = launch_dry_run(
        "tp4_allreduce_decode_m16",
        "--dry-run",
        "--execution-mode",
        "cuda_graph",
        "--stream",
        "nondefault",
    )
    assert "serving_native/tp_allreduce_runner.py" in exact_dry_run
    assert "--execution-mode cuda_graph --stream nondefault" in exact_dry_run

    generic_dry_run = launch_dry_run(
        "--dry-run",
        "linear_attn_o_decode_m16",
    )
    assert "serving_native/runner.py" in generic_dry_run
    assert "tp_allreduce_runner.py" not in generic_dry_run

    graph_default = subprocess.run(
        [
            sys.executable,
            str(HERE / "tp_allreduce_runner.py"),
            "--task",
            "tp4_allreduce_decode_m16",
            "--execution-mode",
            "cuda_graph",
            "--stream",
            "default",
        ],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert graph_default.returncode != 0
    assert "cuda_graph requires --stream nondefault" in graph_default.stderr
    print(f"serving_native selftest OK: {len(WORKLOADS)} fixed workloads")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
