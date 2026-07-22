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
    assert "moe_w2_handoff_decode_m16" in names
    assert "moe_w2_handoff_decode_m32" in names
    assert "moe_compute_region_decode_m16" in names
    assert "moe_compute_region_decode_m32" in names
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

    expected_deepep = {
        "deepep_normal_dispatch_prefill": (
            "deepep_normal_dispatch",
            "prefill",
            8,
            4096,
        ),
        "deepep_normal_combine_prefill": (
            "deepep_normal_combine",
            "prefill",
            8,
            4096,
        ),
        "deepep_ll_dispatch_decode_m16": ("deepep_ll_dispatch", "decode", 8, 16),
        "deepep_ll_combine_decode_m16": ("deepep_ll_combine", "decode", 8, 16),
        "deepep_ll_dispatch_decode_m32": ("deepep_ll_dispatch", "decode", 8, 32),
        "deepep_ll_combine_decode_m32": ("deepep_ll_combine", "decode", 8, 32),
        "ep4_deepep_normal_dispatch_prefill": (
            "deepep_normal_dispatch",
            "prefill",
            4,
            8192,
        ),
        "ep4_deepep_normal_combine_prefill": (
            "deepep_normal_combine",
            "prefill",
            4,
            8192,
        ),
        "ep4_deepep_ll_dispatch_decode_m16": (
            "deepep_ll_dispatch",
            "decode",
            4,
            16,
        ),
        "ep4_deepep_ll_combine_decode_m16": (
            "deepep_ll_combine",
            "decode",
            4,
            16,
        ),
        "ep4_deepep_ll_dispatch_decode_m32": (
            "deepep_ll_dispatch",
            "decode",
            4,
            32,
        ),
        "ep4_deepep_ll_combine_decode_m32": (
            "deepep_ll_combine",
            "decode",
            4,
            32,
        ),
        "ep4_deepep_ll_moe_region_decode_m16": (
            "deepep_ll_moe_region",
            "decode",
            4,
            16,
        ),
        "ep4_deepep_ll_moe_region_decode_m32": (
            "deepep_ll_moe_region",
            "decode",
            4,
            32,
        ),
    }
    actual_deepep = {
        name for name, workload in WORKLOADS.items() if workload.family.startswith("deepep_")
    }
    assert actual_deepep == set(expected_deepep)
    for name, (family, phase, world_size, local_tokens) in expected_deepep.items():
        workload = WORKLOADS[name]
        assert (
            workload.family,
            workload.phase,
            workload.world_size,
            workload.params["local_tokens"],
        ) == (family, phase, world_size, local_tokens)
        assert workload.params["hidden"] == 6144
        assert workload.params["experts"] == 256
        assert workload.params["topk"] == 8
        assert workload.params["max_dispatch_tokens"] == 128
        assert workload.params["experts"] // workload.world_size == (
            32 if world_size == 8 else 64
        )
        expected_scope = (
            "production_ep8_component_requires_acceptance"
            if world_size == 8
            else (
                "diagnostic_ep4_lower_level_eager_no_overlap"
                if family == "deepep_ll_moe_region"
                else "diagnostic_ep4_not_production"
            )
        )
        assert workload.evidence_scope == expected_scope
        if family == "deepep_ll_moe_region":
            assert workload.params["experts_per_rank"] == 64
            assert workload.params["expert_slab"] == 512
            assert workload.params["expected_m"] == local_tokens // 8 + 1
            assert "EP8 evidence" in workload.notes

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
        if workload.family in (
            "moe_grouped_masked",
            "moe_swiglu_quant",
            "moe_w2_handoff",
            "moe_compute_region",
        ):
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
        handoff = WORKLOADS[f"moe_w2_handoff_decode_m{m}"]
        assert handoff.family == "moe_w2_handoff"
        assert handoff.world_size == 1
        assert handoff.evidence_scope == (
            "single_gpu_plan_catalog_handoff_not_current_sglang"
        )
        assert handoff.params == {
            "decode_m": m,
            "experts_per_rank": 32,
            "expert_slab": 1024,
            "expected_m": m // 4,
            "valid_assignments": m * 8,
            "group_size": 128,
            "topk": 8,
            "gate_up": 4096,
            "k": 2048,
            "n": 6144,
        }
        assert "_varlen_deep_gemm_silu_mul_quant" in handoff.source_symbol
        assert "grouped_gemm_nt_f8f8bf16_masked" in handoff.source_symbol
        assert "no DeepEP/EP8 acceptance" in handoff.notes

        region = WORKLOADS[f"moe_compute_region_decode_m{m}"]
        assert region.family == "moe_compute_region"
        assert region.world_size == 1
        assert region.evidence_scope == (
            "single_gpu_plan_catalog_compute_region_not_current_sglang"
        )
        assert region.params == {
            "decode_m": m,
            "experts_per_rank": 32,
            "expert_slab": 1024,
            "expected_m": m // 4,
            "valid_assignments": m * 8,
            "group_size": 128,
            "topk": 8,
            "w13_k": 6144,
            "w13_n": 4096,
            "w2_k": 2048,
            "w2_n": 6144,
        }
        assert region.source_symbol.count("grouped_gemm_nt_f8f8bf16_masked") == 2
        assert "excludes DeepEP dispatch/combine" in region.notes

        source_expected_m = m // 4 + 1
        source_suffix = f"m{m}_current_source_m{source_expected_m}"
        source_w2 = WORKLOADS[f"moe_w2_grouped_decode_{source_suffix}"]
        source_handoff = WORKLOADS[f"moe_w2_handoff_decode_{source_suffix}"]
        source_region = WORKLOADS[f"moe_compute_region_decode_{source_suffix}"]
        for workload in (source_w2, source_handoff, source_region):
            assert workload.params["expected_m"] == source_expected_m
            assert workload.params["current_source_expected_m_headroom"] is True
            assert "Current-source" in workload.notes
        assert source_w2.evidence_scope == "single_gpu_current_sglang_w2_component"
        assert source_handoff.evidence_scope == (
            "single_gpu_current_sglang_handoff_component"
        )
        assert source_region.evidence_scope == (
            "single_gpu_current_sglang_compute_region_without_deepep"
        )
        assert WORKLOADS[f"moe_w2_grouped_decode_m{m}"].evidence_scope == (
            "single_gpu_plan_catalog_component_not_current_sglang"
        )

    sglang_root = Path(os.environ.get("SGLANG_ROOT", REPO_ROOT.parent / "sglang"))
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
            "down_input, down_input_scale = _varlen_deep_gemm_silu_mul_quant(",
            "down_input_scale.dtype != torch.int32",
            'down_gemm_overlap_args = running_state.get("down_gemm_overlap_args", None)',
            "recipe_a=recipe_a_down",
            "recipe_b=recipe_b",
        ),
        "python/sglang/srt/layers/deep_gemm_wrapper/entrypoint.py": (
            "def grouped_gemm_nt_f8f8bf16_masked",
            "fp8_m_grouped_gemm_nt_masked",
            "if envs.SGLANG_DEEPGEMM_PDL.get()",
            "deep_gemm.set_pdl(True)",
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
        ),
        "python/sglang/srt/layers/moe/fused_moe_triton/layer.py": (
            "MaybeTboDeepEPDispatcher(",
            "async_finish=True",
            "return_recv_hook=True",
        ),
        "python/sglang/srt/model_executor/runner_utils/deepep_adapter.py": (
            "class DeepEPCudaGraphRunnerAdapter:",
            "DeepEPBuffer.set_dispatch_mode(self._captured_deepep_mode)",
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
    normal_dispatch = functions["_run_deepep_normal_dispatch"]
    ll_dispatch = functions["_run_deepep_ll_dispatch"]
    reference = functions["reference"]
    w2_from_gateup = functions["_run_moe_w2_from_gateup"]
    w2_handoff = functions["_run_moe_w2_handoff"]
    compute_region = functions["_run_moe_compute_region"]
    ep4_moe_region = functions["_run_deepep_ll_moe_region"]
    moe_result = functions["moe_result"]
    pdl_policy = functions["_apply_deep_gemm_pdl_policy"]
    handoff_probe = functions["_probe_native_moe_handoff_scale"]
    prepare_inputs = functions["prepare_inputs"]
    correctness_snapshot = functions["_correctness_snapshot"]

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

    # Timed DeepEP dispatch helpers must return raw state. Correctness shaping,
    # especially host reads, belongs only in Runtime.project_correctness().
    for function in (normal_dispatch, ll_dispatch):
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
    assert not any(
        isinstance(node, ast.Name) and node.id == "valid"
        for node in ast.walk(normal_dispatch)
    ), "normal timed dispatch must not launch valid-token boolean gathers"

    # Every timed W2-containing path returns raw output. CPU-side valid counts
    # are attached by moe_result and sliced only by project_correctness().
    for function in (
        reference,
        w2_from_gateup,
        w2_handoff,
        compute_region,
        moe_result,
    ):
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
    assert calls_named(reference, "moe_result"), (
        "grouped masked reference must return raw output via Runtime.moe_result"
    )
    assert "valid_counts" in ast.unparse(moe_result)

    w2_source = ast.unparse(w2_from_gateup)
    assert "_varlen_deep_gemm_silu_mul_quant" in w2_source
    assert "deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0" in w2_source
    assert "down_input_scale.dtype != self.torch.int32" in w2_source
    assert "inputs['weight_scale'].dtype != self.torch.int32" in w2_source
    assert "get_mn_major_tma_aligned_packed_ue8m0_tensor" not in w2_source
    assert "get_mn_major_tma_aligned_tensor" not in w2_source
    assert "op_context('moe_down_proj')" in w2_source
    assert calls_named(w2_from_gateup, "empty")
    w2_gemm_call = calls_named(
        w2_from_gateup, "grouped_gemm_nt_f8f8bf16_masked"
    )[0]
    assert keyword_is(w2_gemm_call, "overlap_args", None)
    assert keyword_is(w2_gemm_call, "recipe_a", None)
    assert keyword_is(w2_gemm_call, "recipe_b", None)
    assert any(
        keyword.arg == "max_block_n"
        and isinstance(keyword.value, ast.Constant)
        and keyword.value.value == 256
        for keyword in w2_gemm_call.keywords
    )

    compute_source = ast.unparse(compute_region)
    assert "w13_weight_fp8" in compute_source
    assert "_run_moe_w2_from_gateup" in compute_source
    assert "op_context('moe_gate_proj')" in compute_source
    w13_gemm_call = calls_named(
        compute_region, "grouped_gemm_nt_f8f8bf16_masked"
    )[0]
    assert keyword_is(w13_gemm_call, "overlap_args", None)
    assert keyword_is(w13_gemm_call, "recipe_a", None)
    assert keyword_is(w13_gemm_call, "recipe_b", None)

    # Production sets DeepGEMM PDL during worker setup. The standalone runtime
    # must resolve that env policy before input construction, never in a timed call.
    pdl_source = ast.unparse(pdl_policy)
    assert "SGLANG_DEEPGEMM_PDL.get()" in pdl_source
    assert "set_pdl(True)" in pdl_source
    assert "get_pdl()" in pdl_source
    assert "set_pdl(False)" not in pdl_source
    assert "setter_called" in pdl_source
    assert "applied_before_input_setup_and_timing" in pdl_source
    assert "self._deep_gemm_pdl_policy = self._apply_deep_gemm_pdl_policy()" in runner_source
    assert '"deep_gemm_pdl": self._deep_gemm_pdl_policy' in runner_source

    probe_source = ast.unparse(handoff_probe)
    assert "scale_dtype_before_w2_adapter" in probe_source
    assert "native_packed_int32_ue8m0" in probe_source
    assert "online_w2_scale_adapter_required" in probe_source
    assert "probe_scale.dtype != self.torch.int32" in probe_source
    assert "probe_excluded_from_timing" in probe_source
    assert '"moe_handoff_probe": self._moe_handoff_probe' in runner_source

    # Shared grouped outputs are poisoned before each arm. W2-containing
    # candidates receive a second correctness check built after timing.
    assert calls_named(prepare_inputs, "fill_")
    assert calls_named(correctness_snapshot, "prepare_inputs")
    assert "post_timing_fresh_inputs_checked" in runner_source
    assert "fresh_inputs = runtime.build_inputs()" in runner_source

    ep4_region_source = ast.unparse(ep4_moe_region)
    assert "_run_deepep_ll_dispatch" in ep4_region_source
    assert "_run_moe_w2_from_gateup" in ep4_region_source
    assert "low_latency_combine" in ep4_region_source
    assert "return_recv_hook=True" in ep4_region_source
    assert "hook()" in ep4_region_source
    assert "hidden_scale.dtype != self.torch.int32" in ep4_region_source
    assert "op_context('moe_gate_proj')" in ep4_region_source
    assert "correctness_kind" in ep4_region_source
    assert "_DEEPEP_LL_MOE_REGION" in ep4_region_source
    assert "inputs['masked_m'] = masked_m" not in ep4_region_source
    assert not any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in {"item", "tolist", "cpu", "numpy"}
        for node in ast.walk(ep4_moe_region)
    ), "lower-level EP4 timed composition must not perform host reads"
    assert runner_source.index("del inputs") < runner_source.index(
        "fresh_inputs = runtime.build_inputs()"
    )
    assert "deepep_ll_moe_region" in ast.unparse(
        functions["_needs_fresh_post_timing_correctness"]
    )
    assert "fresh_repeat_allclose_passed" in runner_source
    assert "global_received_tokens" in runner_source
    assert "runtime._collect_correctness_state = True" in runner_source
    assert "if not self._collect_correctness_state" in ep4_region_source
    assert "if self._collect_correctness_state" in w2_source
    assert any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "sglang_per_token_group_quant_fp8"
        for node in ast.walk(normal_dispatch)
    ), "normal dispatch must time production BF16-to-FP8/UE8M0 packing"

    layout_call = calls_named(normal_dispatch, "get_dispatch_layout")[0]
    normal_call = calls_named(normal_dispatch, "dispatch")[0]
    assert keyword_is(layout_call, "async_finish", True)
    assert keyword_is(normal_call, "async_finish", True)
    assert {keyword.arg for keyword in layout_call.keywords} >= {
        "previous_event",
        "allocate_on_comm_stream",
    }
    assert {keyword.arg for keyword in normal_call.keywords} >= {
        "previous_event",
        "allocate_on_comm_stream",
    }

    ll_call = calls_named(ll_dispatch, "low_latency_dispatch")[0]
    assert keyword_is(ll_call, "async_finish", False)
    assert keyword_is(ll_call, "return_recv_hook", True)
    assert any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "hook"
        for node in ast.walk(ll_dispatch)
    )

    normal_combine_call = calls_named(reference, "combine")[0]
    assert keyword_is(normal_combine_call, "async_finish", True)
    assert {keyword.arg for keyword in normal_combine_call.keywords} >= {
        "previous_event",
        "allocate_on_comm_stream",
    }
    ll_combine_call = calls_named(reference, "low_latency_combine")[0]
    assert keyword_is(ll_combine_call, "async_finish", False)
    assert keyword_is(ll_combine_call, "return_recv_hook", True)

    assert '"schema_version": 3' in runner_source
    assert '"local_samples_ms_by_rank"' in runner_source
    assert '"sample_order"' in runner_source
    assert "serving_native.measure." in runner_source
    assert "torch.cuda.nvtx.range_push" in runner_source
    assert "torch.cuda.nvtx.range_pop" in runner_source
    assert '"provenance": provenance' in runner_source
    assert '"candidate_metadata"' in runner_source
    assert '"buffer_sizing_configs"' in runner_source
    assert "allocation_envelope" in runner_source
    assert "paired CONFIG A/B requires the audited stock DeepEP binary" in runner_source
    assert "reference requires DeepEP's stock internal Config" in runner_source

    direct_source = (HERE / "candidates" / "moe_w2_direct_launch.py").read_text()
    reuse_source = (HERE / "candidates" / "moe_w2_reuse_output_floor.py").read_text()
    registry_source = (
        HERE / "candidates" / "moe_w2_registry_integration.py"
    ).read_text()
    for candidate_source in (direct_source, reuse_source):
        assert "get_mn_major_tma_aligned_packed_ue8m0_tensor" not in candidate_source
        assert "get_mn_major_tma_aligned_tensor" not in candidate_source
    assert 'op_context("moe_down_proj")' in reuse_source
    assert '"role": "production_registry_integration_trial"' in registry_source
    assert '"overlap_recipe_policy": "wrapper_fails_closed_to_stock"' in registry_source
    assert "dispatch.config.is_enabled = _candidate_enabled" in registry_source
    assert "return runtime.reference(inputs)" in registry_source

    graph_source = (HERE / "tools" / "moe_w2_graph_replay_check.py").read_text()
    assert 'parser.add_argument("--candidate")' in graph_source
    assert "_poison_graph_output(captured, torch)" in graph_source
    assert "fresh_stock_eager_oracle" in graph_source
    assert "source.flip(1).clone()" in graph_source
    assert "_assert_all_gpu_lock()" in graph_source

    campaign_source = (
        HERE / "tools" / "run_moe_w2_decode_pack_launch_campaign.sh"
    ).read_text()
    assert "export SGLANG_GLM52_OPT=0" in campaign_source
    assert "export SGLANG_DEEPGEMM_PDL=1" in campaign_source
    assert "export SGLANG_OPT_USE_JIT_EP_ACTIVATION=1" in campaign_source
    assert "export SGLANG_MASKED_GEMM_FAST_ACT=0" in campaign_source
    assert "cuda_api_trace" in campaign_source
    assert "nvidia_smi_state_end" in campaign_source
    assert 'lock_descriptors=(8 9 10 11 12)' in campaign_source
    assert "single_gpu_plan_catalog_shape" in campaign_source
    assert "single_gpu_current_sglang_shape" in campaign_source
    assert 'graph_direct_${workload}' in campaign_source
    assert 'graph_reuse_${workload}' in campaign_source
    assert 'graph_registry_${workload}' in campaign_source
    assert 'nsys_registry_${workload}' in campaign_source
    assert "EXPECTED_DIRECT_CANDIDATE_SHA256" in campaign_source
    assert '"$PY" "$SUMMARIZER" "$OUTPUT_DIR" --strict' in campaign_source
    assert "reducer_status" in campaign_source

    for path in HERE.glob("*.py"):
        ast.parse(path.read_text(), filename=str(path))
    for path in (HERE / "candidates").glob("*.py"):
        ast.parse(path.read_text(), filename=str(path))
    for path in (HERE / "tools").glob("*.py"):
        ast.parse(path.read_text(), filename=str(path))
    print(f"serving_native selftest OK: {len(WORKLOADS)} fixed workloads")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
