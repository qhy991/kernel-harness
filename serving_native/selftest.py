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
    assert "moe_w13_grouped_decode_m16" in names
    assert "moe_w2_grouped_decode_m32" in names
    assert "moe_w2_grouped_decode_m16_current_source_m5" in names
    assert "moe_w2_grouped_decode_m32_current_source_m9" in names
    assert "deepep_normal_dispatch_prefill" in names
    assert "deepep_ll_combine_decode_m16" in names
    assert "deepep_ll_combine_decode_m32" in names
    assert "tp4_allreduce_decode_m16" in names
    assert "tp4_allreduce_decode_m32" in names
    assert "tp4_allgather_decode_m16" in names
    assert "ep4_deepep_ll_dispatch_decode_m16" in names
    assert "ep4_deepep_ll_combine_decode_m32" in names
    assert "ep4_deepep_ll_moe_region_decode_m16" in names
    assert "ep4_deepep_ll_moe_region_decode_m32" in names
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
            expected_m = m // 4 + (
                1
                if workload.params.get("current_source_expected_m_headroom")
                else 0
            )
            assert workload.params["expected_m"] == expected_m
            assert workload.params["valid_assignments"] == m * 8

    for m in decode_ms:
        expected_m = m // 4 + 1
        source = WORKLOADS[
            f"moe_w2_grouped_decode_m{m}_current_source_m{expected_m}"
        ]
        assert source.params["current_source_expected_m_headroom"] is True
        assert source.params["expected_m"] == expected_m
        assert "Current-source" in source.notes

        ep4_region = WORKLOADS[f"ep4_deepep_ll_moe_region_decode_m{m}"]
        assert ep4_region.family == "deepep_ll_moe_region"
        assert ep4_region.world_size == 4
        assert ep4_region.params["local_tokens"] == m
        assert ep4_region.params["experts_per_rank"] == 64
        assert ep4_region.params["expert_slab"] == 512
        assert ep4_region.params["expected_m"] == m // 8 + 1
        assert ep4_region.evidence_scope == (
            "diagnostic_ep4_lower_level_eager_no_overlap"
        )
        assert "EP8 evidence" in ep4_region.notes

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
            "trtllm_batch_decode_with_kv_cache_mla",
            'backend="trtllm-gen"',
        ),
        "python/sglang/srt/layers/moe/moe_runner/deep_gemm.py": (
            "def _varlen_deep_gemm_silu_mul_quant",
        ),
        "python/sglang/srt/layers/deep_gemm_wrapper/entrypoint.py": (
            "def grouped_gemm_nt_f8f8bf16_masked",
            "fp8_m_grouped_gemm_nt_masked",
            "def update_deep_gemm_config",
            "deep_gemm.set_pdl(True)",
        ),
        "python/sglang/srt/environ.py": (
            "SGLANG_DEEPGEMM_PDL = EnvBool(True)",
        ),
        "python/sglang/srt/layers/moe/token_dispatcher/deepep.py": (
            "class DeepEPBuffer:",
            "DeepEPBuffer.get_deepep_buffer(",
            "buffer.dispatch(",
            "buffer.combine(",
            "buffer.low_latency_dispatch(",
            "buffer.low_latency_combine(",
            "hidden_states.shape[0] * buffer.group_size * topk_ids.shape[1]",
            "+ self.num_experts",
            ") // self.num_experts",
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

    runner_source = (HERE / "runner.py").read_text()
    runner_tree = ast.parse(runner_source, filename=str(HERE / "runner.py"))
    functions = {
        node.name: node
        for node in ast.walk(runner_tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    ll_dispatch = functions["_run_deepep_ll_dispatch"]
    ep4_region = functions["_run_deepep_ll_moe_region"]

    def calls_named(function, name):
        return [
            node
            for node in ast.walk(function)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == name
        ]

    def keyword_is(call, name, value):
        return any(
            keyword.arg == name
            and isinstance(keyword.value, ast.Constant)
            and keyword.value.value is value
            for keyword in call.keywords
        )

    # Device-to-host correctness shaping must stay outside the event-timed
    # dispatch and composed-region methods.
    for function in (ll_dispatch, ep4_region):
        forbidden_host_reads = [
            node.func.attr
            for node in ast.walk(function)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in {"item", "tolist", "cpu", "numpy"}
        ]
        assert not forbidden_host_reads, (
            f"{function.name} performs timed host reads: {forbidden_host_reads}"
        )

    dispatch_source = ast.unparse(ll_dispatch)
    assert "return_recv_hook=True" in dispatch_source
    assert "async_finish=False" in dispatch_source
    assert "hook()" in dispatch_source

    region_source = ast.unparse(ep4_region)
    assert "_varlen_deep_gemm_silu_mul_quant" in region_source
    assert "low_latency_combine" in region_source
    assert "return_recv_hook=True" in region_source
    assert "hook()" in region_source
    assert "op_context('moe_gate_proj')" in region_source
    assert "op_context('moe_down_proj')" in region_source
    assert "inputs['masked_m'] = masked_m" not in region_source
    assert calls_named(ep4_region, "fill_"), (
        "untimed correctness mode must poison fresh W13/W2 outputs"
    )
    gemm_calls = calls_named(ep4_region, "grouped_gemm_nt_f8f8bf16_masked")
    assert len(gemm_calls) == 2
    for call in gemm_calls:
        assert keyword_is(call, "overlap_args", None)
        assert keyword_is(call, "recipe_a", None)
        assert keyword_is(call, "recipe_b", None)

    assert "runtime._collect_correctness_state = True" in runner_source
    assert "fresh_inputs = runtime.build_inputs()" in runner_source
    assert "_require_distinct_tensor_storage" in runner_source
    assert '"all_storage_distinct": True' in runner_source
    assert "fresh_repeat_allclose_passed" in runner_source
    assert '"independent_math_oracle": False' in runner_source
    assert "global_received_tokens" in runner_source

    pdl_apply = functions["_apply_production_deep_gemm_pdl"]
    pdl_restore = functions["restore_production_deep_gemm_pdl"]
    pdl_apply_source = ast.unparse(pdl_apply)
    pdl_restore_source = ast.unparse(pdl_restore)
    assert "envs.SGLANG_DEEPGEMM_PDL.get()" in pdl_apply_source
    assert "set_pdl(True)" in pdl_apply_source
    assert "torch.cuda.set_device" not in pdl_apply_source
    assert "set_pdl(self._deep_gemm_pdl_original)" in pdl_restore_source
    assert '"active_during_setup_and_measurement"' in runner_source
    assert '"deep_gemm_pdl_policy"' in runner_source
    assert "runtime.restore_production_deep_gemm_pdl()" in runner_source
    assert runner_source.index("torch.cuda.set_device(self.local_rank)") < runner_source.index(
        "self._apply_production_deep_gemm_pdl()"
    )
    assert runner_source.index("fresh_inputs = runtime.build_inputs()") < runner_source.index(
        "del inputs, fresh_inputs"
    )

    for path in HERE.glob("*.py"):
        ast.parse(path.read_text(), filename=str(path))
    for path in (HERE / "candidates").glob("*.py"):
        ast.parse(path.read_text(), filename=str(path))
    print(f"serving_native selftest OK: {len(WORKLOADS)} fixed workloads")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
