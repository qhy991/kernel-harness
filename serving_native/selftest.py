"""GPU-free structural checks for the serving-native suite."""

from __future__ import annotations

import ast
import json
import os
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from serving_native.context_matrix import validate_profile
from serving_native.runner import (
    _rank_sample_summary,
    _summarize_deepep_wait_recv_matrix,
    _terminal_verdict,
)
from serving_native.workloads import WORKLOADS, with_kv_contexts


def main() -> int:
    assert len(WORKLOADS) == len(set(WORKLOADS))
    assert {workload.world_size for workload in WORKLOADS.values()} == {1, 4, 8}
    assert all(workload.params for workload in WORKLOADS.values())
    assert all(workload.source_symbol for workload in WORKLOADS.values())
    reference_env = HERE / "reference_glm52_opt.env"
    assert reference_env.read_text().splitlines()[-1] == "SGLANG_GLM52_OPT=0"

    rank_summary = _rank_sample_summary([[1.0, 2.0], [3.0, 4.0]])
    assert rank_summary["per_rank_median_ms"] == [2.0, 3.0]
    assert rank_summary["slowest_rank"] == 1
    assert rank_summary["fastest_rank"] == 0
    assert rank_summary["median_within_sample_spread_ms"] == 1.0

    wait_summary = _summarize_deepep_wait_recv_matrix(
        [[0, 5], [1, 0]],
        call_count=2,
        route_assignment_matrix=[[2, 1], [1, 2]],
        unique_token_route_matrix=[[1, 1], [1, 1]],
    )
    assert wait_summary["row_sums"] == [5, 1]
    assert wait_summary["column_sums"] == [1, 5]
    assert wait_summary["hottest_cells"][0] == {
        "row": 0,
        "column": 1,
        "value": 5,
        "value_per_call": 2.5,
    }
    assert wait_summary["routing_load_per_call"][
        "wait_counter_per_expert_assignment_by_column"
    ] == [1 / 6, 5 / 6]

    assert _terminal_verdict(
        wait_recv_error=None,
        candidate_present=False,
        pre_correct=True,
        post_correct=True,
        protocol_probe_reasons=["reference lane"],
        lane_errors={},
        unstable_modes=[],
        leaf_gate_ok=False,
    ) == (0, "REFERENCE_MEASUREMENT")
    assert _terminal_verdict(
        wait_recv_error=None,
        candidate_present=False,
        pre_correct=True,
        post_correct=True,
        protocol_probe_reasons=["reference lane"],
        lane_errors={"graph": "capture failed"},
        unstable_modes=[],
        leaf_gate_ok=False,
    ) == (1, "EXECUTION_MODE_UNAVAILABLE")

    deepep_configs = sorted((HERE / "deepep_configs").glob("b300_ep8_num_sms*.json"))
    assert [path.stem.rsplit("num_sms", 1)[1] for path in deepep_configs] == [
        "24",
        "40",
        "48",
        "64",
    ]
    for path in deepep_configs:
        config = json.loads(path.read_text())
        expected_sms = int(path.stem.rsplit("num_sms", 1)[1])
        assert config["normal_dispatch"]["num_sms"] == expected_sms
        assert config["normal_combine"]["num_sms"] == expected_sms

    names = set(WORKLOADS)
    assert "linear_indexer_wq_b_decode_m16" in names
    assert "linear_indexer_wq_b_decode_m32" in names
    assert "indexer_wk_weights_decode_m16" in names
    assert "dsa_trtllm_decode_m32" in names
    assert "moe_w13_grouped_decode_m16" in names
    assert "moe_w2_grouped_decode_m32" in names
    for m in (1, 2, 4, 8, 12, 16):
        assert f"b300_moe_w13_grouped_decode_m{m}" in names
        assert f"b300_moe_swiglu_quant_decode_m{m}" in names
        assert f"b300_moe_swiglu_quant_ep_skew_decode_m{m}" in names
        assert f"b300_moe_swiglu_quant_ep_hotspot_decode_m{m}" in names
        assert f"b300_moe_w2_grouped_decode_m{m}" in names
    assert "b300_deepep_ll_dispatch_decode_m16" in names
    assert "b300_deepep_ll_combine_decode_m16" in names
    assert "b300_moe_w2_deepep_ll_combine_decode_m16" in names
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

    b300_swiglu = WORKLOADS["b300_moe_swiglu_quant_decode_m16"]
    assert b300_swiglu.target_hardware == "NVIDIA B300 SXM6 AC"
    assert b300_swiglu.required_compute_capability == (10, 3)
    assert b300_swiglu.params["experts_per_rank"] == 32
    assert b300_swiglu.params["expert_slab"] == 8192
    assert b300_swiglu.params["valid_assignments"] == 128
    assert b300_swiglu.params["route_profile"] == "source_balanced_proxy"
    assert b300_swiglu.deployment_contract["kv_context"] == 32768

    b300_swiglu_skew = WORKLOADS["b300_moe_swiglu_quant_ep_skew_decode_m16"]
    assert b300_swiglu_skew.params["source_assignments"] == 128
    assert b300_swiglu_skew.params["valid_assignments"] == 143
    b300_swiglu_hotspot = WORKLOADS[
        "b300_moe_swiglu_quant_ep_hotspot_decode_m16"
    ]
    assert b300_swiglu_hotspot.params["source_assignments"] == 128
    assert b300_swiglu_hotspot.params["valid_assignments"] == 1024

    b300_dispatch = WORKLOADS["b300_deepep_ll_dispatch_decode_m16"]
    assert b300_dispatch.world_size == 8
    assert b300_dispatch.required_compute_capability == (10, 3)
    assert b300_dispatch.params["local_tokens"] == 16
    assert b300_dispatch.params["max_dispatch_tokens"] == 1024
    assert b300_dispatch.deployment_contract["kv_context"] == 32768

    b300_w2_combine = WORKLOADS["b300_moe_w2_deepep_ll_combine_decode_m16"]
    assert b300_w2_combine.world_size == 8
    assert b300_w2_combine.family == "moe_w2_deepep_ll_combine"
    assert b300_w2_combine.params["expert_slab"] == 8192
    assert b300_w2_combine.params["max_dispatch_tokens"] == 1024

    valid_cta_candidate = (
        Path(__file__).resolve().parent / "candidates" / "moe_swiglu_valid_cta.py"
    )
    assert valid_cta_candidate.is_file()
    compile(valid_cta_candidate.read_text(), str(valid_cta_candidate), "exec")
    harness_candidate = (
        Path(__file__).resolve().parent
        / "evidence"
        / "moe_swiglu_quant_b300"
        / "harness_candidate.py"
    )
    assert harness_candidate.is_file()
    compile(harness_candidate.read_text(), str(harness_candidate), "exec")
    alignment_candidate = HERE / "candidates" / "moe_grouped_alignment16.py"
    assert alignment_candidate.is_file()
    compile(alignment_candidate.read_text(), str(alignment_candidate), "exec")

    alignment_evidence = json.loads(
        (HERE / "evidence" / "moe_alignment_b300" / "validation-20260802.json")
        .read_text()
    )
    assert alignment_evidence["status"] == (
        "graph-only-leaf-win-serving-no-regression"
    )
    assert alignment_evidence["contract"]["kv_context_tokens"] == 32768
    assert alignment_evidence["contract"]["global_batch"] == 128
    assert alignment_evidence["contract"]["captured_local_m_buckets"] == [
        1,
        2,
        4,
        8,
        12,
        16,
    ]
    for op in ("w13", "w2"):
        mode_gate = alignment_evidence["m16_execution_mode_gate"][op]
        assert mode_gate["eager"]["passes_3pct_gate"] is False
        assert mode_gate["graph"]["passes_3pct_gate"] is True
    alignment_rows = alignment_evidence["graph_bucket_sweep"]["rows"]
    assert {(row["op"], row["m"]) for row in alignment_rows} == {
        (op, m) for op in ("w13", "w2") for m in (1, 2, 4, 8, 12, 16)
    }
    assert all(row["paired_p10_speedup"] >= 1.03 for row in alignment_rows)
    assert alignment_evidence["graph_bucket_sweep"][
        "all_unseen_seed_checks_passed"
    ] is True
    serving_check = alignment_evidence["fixed_kv_serving_non_regression"]
    assert serving_check["samples"] >= 3
    assert serving_check["cache_hit_rate"] >= 0.99

    deepep_evidence = json.loads(
        (HERE / "evidence" / "deepep_b300" / "validation-20260802.json")
        .read_text()
    )
    assert deepep_evidence["status"] == (
        "graph-native-baseline-complete-arrival-tail-no-go-"
        "eager-config-no-go-zero-copy-no-go"
    )
    assert deepep_evidence["contract"]["kv_context_tokens"] == 32768
    assert deepep_evidence["contract"]["global_batch"] == 128
    assert deepep_evidence["wait_counter_diagnostic"][
        "global_shape_after_all_gather"
    ] == [8, 8]
    route_followup = deepep_evidence["route_normalized_followup"]
    assert route_followup["fixed_route_matrices_identical"] is True
    assert len(route_followup["runs"]) == 3
    assert {run["hottest_column"] for run in route_followup["runs"]} == {7}
    assert all(
        abs(run["pearson_wait_vs_expert_assignments"]) < 0.2
        for run in route_followup["runs"]
    )
    graph_reference = deepep_evidence["graph_native_reference"]
    assert graph_reference["dispatch"][
        "all_rank_eager_graph_multiset_correctness"
    ] is True
    assert graph_reference["combine"]["all_rank_eager_graph_correctness"] is True
    assert graph_reference["dispatch"]["median_ms"] < 0.04
    assert graph_reference["combine"]["median_ms"] < 0.04
    arrival_followup = deepep_evidence["production_graph_arrival_followup"]
    assert arrival_followup["unprofiled_cross_check"][
        "maximum_observed_start_skew_as_tpot_pct"
    ] < 0.5
    assert arrival_followup["decision"].startswith("NO-GO")
    qp_probe = deepep_evidence["qp40_probe"]
    assert qp_probe["dispatch_plus_combine_ms"]["candidate"] > qp_probe[
        "dispatch_plus_combine_ms"
    ]["baseline"]
    assert qp_probe["decision"].startswith("NO-GO")
    assert deepep_evidence["w2_registered_buffer_zero_copy"]["decision"] == (
        "NO-GO and reverted"
    )

    graph_arrival_evidence = json.loads(
        (
            HERE
            / "evidence"
            / "deepep_b300"
            / "nsys-graph-arrival-20260802.json"
        ).read_text()
    )
    assert graph_arrival_evidence["status"] == (
        "nsys-millisecond-entry-skew-rejected-as-profiler-artifact"
    )
    profiled_traces = graph_arrival_evidence["profiled_traces"]
    assert len(profiled_traces) == 3
    assert all(
        trace["entry_vs_dispatch_pearson"] > 0.999
        for trace in profiled_traces
    )
    assert all(
        trace["layer0_phase0_tail_after_latest_arrival_p99_us"] < 20
        for trace in profiled_traces
    )
    unprofiled = graph_arrival_evidence["unprofiled_cross_check"]
    assert unprofiled["contract"]["deepep_mode"] == "low_latency"
    assert unprofiled["host_replay_call_duration_us"]["p99"] < 50
    assert all(
        skew < 100
        for skew in unprofiled["graph_index_mod4_call_start_skew_p50_us"].values()
    )
    assert unprofiled["nsys_to_unprofiled_host_call_p50_ratio"] > 100
    assert unprofiled["maximum_observed_host_start_skew_as_tpot_pct"] < 0.5

    dsa_m16 = WORKLOADS["dsa_trtllm_decode_m16"]
    assert dsa_m16.kv_cache_dependency == "direct-paged-kv"
    assert dsa_m16.context_contract["runtime_override"] == (
        "--kv-context or --kv-contexts"
    )
    scalar_context = with_kv_contexts(dsa_m16, [32768])
    assert scalar_context.params["context"] == 32768
    assert scalar_context.params["context_lengths"] == [32768] * 16
    ragged_contexts = list(range(1024, 1024 * 17, 1024))
    ragged_context = with_kv_contexts(dsa_m16, ragged_contexts)
    assert ragged_context.params["context"] == 16384
    assert ragged_context.params["context_lengths"] == ragged_contexts
    try:
        with_kv_contexts(dsa_m16, [1024, 2048])
    except ValueError:
        pass
    else:
        raise AssertionError("short ragged KV vectors must not be silently cycled")

    profiles = sorted((HERE / "context_profiles").glob("*.json"))
    assert profiles, "at least one context profile example is required"
    for profile_path in profiles:
        profile = validate_profile(profile_path)
        assert profile["production_evidence"] is False, (
            "repository examples must never impersonate traced production evidence"
        )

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
            if workload.required_compute_capability == (10, 3):
                assert m in {1, 2, 4, 8, 12, 16}
                assert workload.params["expected_m"] == (
                    m * 8 * 8 + 256
                ) // 256
            else:
                assert m in decode_ms
                assert workload.params["expected_m"] == m // 4
            route_profile = workload.params.get(
                "route_profile", "source_balanced_proxy"
            )
            if route_profile == "ep_skew":
                assert workload.params["valid_assignments"] == (
                    m * 8 * 143 + 127
                ) // 128
            elif route_profile == "ep_hotspot":
                assert workload.params["valid_assignments"] == m * 8 * 8
            else:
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
            "trtllm_batch_decode_with_kv_cache_mla",
            'backend="trtllm-gen"',
            "total_kv_tokens < total_q_tokens * 512",
            "TopkTransformMethod.RAGGED",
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
    source_checked = sglang_root.is_dir()
    if source_checked:
        for relative, needles in source_checks.items():
            source = (sglang_root / relative).read_text()
            for needle in needles:
                assert needle in source, f"production source contract drift: {relative}: {needle}"

    for path in HERE.glob("*.py"):
        ast.parse(path.read_text(), filename=str(path))
    for path in (HERE / "candidates").glob("*.py"):
        ast.parse(path.read_text(), filename=str(path))
    print(f"serving_native selftest OK: {len(WORKLOADS)} fixed workloads; "
          f"production_source={'checked' if source_checked else 'skipped (SGLANG_ROOT absent)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
