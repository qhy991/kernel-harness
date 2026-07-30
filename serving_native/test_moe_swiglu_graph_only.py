"""CPU-only contracts for the graph-only MoE SwiGLU + packed-quant dispatch."""

from __future__ import annotations

import ast
from pathlib import Path

from serving_native import moe_swiglu_graph_only_gpu_contract as contract
from serving_native import moe_swiglu_region_ceiling_probe as ceiling

# This round's dedicated worktree. The o_proj / fused_qkv_a / W2 tests each pin
# their own tree, so a stale pin cannot silently validate the wrong sglang.
SGLANG_ROOT = Path(
    "/home/qinhaiyan/glm52-hotspot-goal-runs/worktrees/moe-swiglu-decode/sglang"
)
DISPATCH = SGLANG_ROOT / "python/sglang/srt/layers/glm52_opt/dispatch.py"
REGISTRY = SGLANG_ROOT / "python/sglang/srt/layers/glm52_opt/registry.py"
CONFIG = SGLANG_ROOT / "python/sglang/srt/layers/glm52_opt/config.py"
PROVIDER_HOOK = SGLANG_ROOT / "python/sglang/srt/layers/glm52_opt/hotspot_provider.py"
CALL_SITE = SGLANG_ROOT / "python/sglang/srt/layers/moe/moe_runner/deep_gemm.py"
PROVIDER = (
    Path(__file__).resolve().parent / "providers" / "moe_swiglu_quant_decode_validcta.py"
)
CONTRACT = Path(contract.__file__)
CEILING = Path(ceiling.__file__)


def _function(path: Path, name: str) -> ast.FunctionDef:
    tree = ast.parse(path.read_text())
    return next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == name
    )


def _hotspot_specs() -> dict[str, dict[str, ast.expr]]:
    tree = ast.parse(REGISTRY.read_text())
    table = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id == "_HOTSPOT_DECODE"
    )
    return {
        key.value: {kw.arg: kw.value for kw in value.keywords}
        for key, value in zip(table.value.keys, table.value.values)
    }


def test_hotspot_decode_graph_only_ops_are_exactly_w2_and_act_quant():
    graph_only = {
        op
        for op, kwargs in _hotspot_specs().items()
        if isinstance(kwargs.get("graph_only"), ast.Constant)
        and kwargs["graph_only"].value is True
    }
    assert graph_only == {"moe_down_proj", "moe_act_quant"}


def test_moe_act_quant_spec_pins_the_frozen_activation_abi():
    spec = _hotspot_specs()["moe_act_quant"]
    assert spec["kind"].value == "moe_act_quant"
    assert spec["implementation"].value == "hotspot_plugin"
    assert spec["profiler_name"].value == "infini_kernel_glm52_moe_swiglu_quant_decode"
    assert [e.value for e in spec["m_values"].elts] == [16, 32]
    # gate-up 4096 in, hidden 2048 out, E32 over a 1024-row expert slab, topk 8.
    assert spec["k"].value == 4096
    assert spec["n"].value == 2048
    assert spec["num_groups"].value == 32
    assert spec["slab_m"].value == 1024
    assert spec["topk"].value == 8
    # expected_m is not an argument of this kernel, so the spec must not pin it.
    assert "expected_m_values" not in spec


def test_graph_only_decline_precedes_abi_and_miss_accounting():
    """The eager decline must not launch, match the ABI, or take the hit lock."""
    source = ast.unparse(_function(DISPATCH, "try_dispatch_moe_act_quant"))
    decline = source.index("_graph_only_declines")
    assert decline < source.index("_moe_act_quant_abi_matches")
    assert decline < source.index("run_hotspot_moe_swiglu_quant")
    assert decline < source.index("_record_hit")
    # The one _record_miss before the guard is the no-spec path, which cannot
    # reach a provider launch either.
    assert source.index("moe_act_no_spec") < decline
    assert source.index("moe_act_abi") > decline


def test_unsupported_semantic_modes_fail_closed_before_lookup():
    source = ast.unparse(_function(DISPATCH, "try_dispatch_moe_act_quant"))
    guard = source.index("swiglu_limit is not None")
    for token in (
        "gemm1_alpha is not None",
        "gemm1_clamp_limit is not None",
        "swizzle",
        "not packed_ue8m0",
        "masked_m is None",
    ):
        assert token in source
    assert guard < source.index("lookup(")


def test_graph_only_env_is_registered_and_defaults_on():
    source = CONFIG.read_text()
    assert '"SGLANG_GLM52_MOE_ACT_QUANT_GRAPH_ONLY"' in source
    tree = ast.parse(source)
    mapping = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "_GRAPH_ONLY_ENV_BY_OP"
    )
    entries = {
        key.value: value.value
        for key, value in zip(mapping.value.keys, mapping.value.values)
    }
    assert entries["moe_act_quant"] == "SGLANG_GLM52_MOE_ACT_QUANT_GRAPH_ONLY"
    # Default-on: graph_only_enabled falls back to "1".
    assert 'os.environ.get(key, "1")' in source


def test_op_alias_and_default_op_set_include_act_quant():
    source = CONFIG.read_text()
    assert '"moe_swiglu_quant": "moe_act_quant"' in source
    assert '"moe_act_quant"' in source


def test_call_site_falls_back_to_the_unmodified_stock_kernel():
    """A declining dispatch must still run stock, in the same branch."""
    source = CALL_SITE.read_text()
    hook = source.index("try_dispatch_moe_act_quant")
    stock = source.index("silu_and_mul_masked_post_quant(", hook)
    assert "if not try_dispatch_moe_act_quant(" in source
    # The stock call must sit inside the negated guard, after it.
    assert stock > hook
    assert "scale_ue8m0=packed_ue8m0" in source[stock : stock + 400]


def test_provider_declares_api_v1_and_the_prefixed_symbol():
    source = PROVIDER.read_text()
    tree = ast.parse(source)
    assigns = {
        node.targets[0].id: node.value
        for node in tree.body
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
    }
    assert assigns["INFINI_KERNEL_API_VERSION"].value == 1
    assert (
        assigns["KERNEL_SYMBOL"].value
        == "infini_kernel_glm52_moe_swiglu_quant_decode_validcta"
    )
    # The Triton entry point name becomes the cubin __global__ symbol.
    kernel = _function(PROVIDER, "infini_kernel_glm52_moe_swiglu_quant_decode_validcta")
    assert kernel.name.startswith("infini_kernel_glm52_moe_swiglu_quant_decode")
    # The registered API-v1 callback name for this op.
    assert any(
        isinstance(node, ast.FunctionDef) and node.name == "moe_swiglu_quant"
        for node in tree.body
    )
    assert '"moe_act_quant": "moe_swiglu_quant"' in PROVIDER_HOOK.read_text()


def test_provider_pins_the_frozen_abi_constants():
    tree = ast.parse(PROVIDER.read_text())
    assigns = {
        node.targets[0].id: node.value.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and isinstance(node.value, ast.Constant)
    }
    assert assigns["NUM_EXPERTS"] == 32
    assert assigns["EXPERT_SLAB"] == 1024
    assert assigns["GATE_UP"] == 4096
    assert assigns["HIDDEN"] == 2048
    assert assigns["GROUP_SIZE"] == 128
    assert assigns["TOPK"] == 8


def test_provider_kernel_keeps_stock_pdl_placement_and_cannot_truncate():
    source = ast.unparse(
        _function(PROVIDER, "infini_kernel_glm52_moe_swiglu_quant_decode_validcta")
    )
    wait = source.index("gdc_wait()")
    # The mask scan runs before the wait so it overlaps the producer's tail.
    assert source.index("masked_m_ptr") < wait
    # The producer's output may only be read after the wait: every row body
    # call, peeled or looped, sits after it.
    assert source.index("_row_body(") > wait
    # A strided loop, not a one-row-per-program grid: a mask with more live rows
    # than the host hint must not be silently truncated. The first iteration is
    # peeled so the frozen one-row case stays straight-line.
    assert "while row < total" in source
    assert "row += num_programs" in source
    assert source.index("if work_id < total") < source.index("while row < total")

    body = ast.unparse(_function(PROVIDER, "_row_body"))
    # The dependent launch is signalled before the stores, as stock does.
    assert body.index("gdc_launch_dependents()") < body.index("tl.store(output_base")
    assert body.index("tl.load(input_base") < body.index("gdc_launch_dependents()")


def test_provider_launches_the_host_known_grid():
    source = ast.unparse(_function(PROVIDER, "_launch"))
    assert "int(num_real_tokens) * TOPK" in source
    assert "launch_pdl=True" in source


def test_contract_pins_symbols_floors_and_lanes():
    assert contract.CANDIDATE_SYMBOL == (
        "infini_kernel_glm52_moe_swiglu_quant_decode_validcta"
    )
    assert contract.SYMBOL_PREFIX == "infini_kernel_glm52_moe_swiglu_quant_decode"
    assert contract.GRAPH_ONLY_ENV == "SGLANG_GLM52_MOE_ACT_QUANT_GRAPH_ONLY"
    assert contract.OP == "moe_act_quant"
    assert contract.GRAPH_WIN_FLOOR == 1.03
    assert contract.PROVIDER_ENV["SGLANG_GLM52_OPT_PROFILE"] == "hotspot_candidates"
    assert sorted(contract.REGION_WORKLOADS) == [4, 5, 8, 9]
    # Lane H is a control and must never join the pass/fail gate set.
    source = CONTRACT.read_text()
    gates = source[source.index("gates = {") : source.index("evidence[\"gates\"]")]
    assert "lane_h" not in gates
    for lane in ("lane_a", "lane_b", "lane_c", "lane_d", "lane_e", "lane_f", "lane_g"):
        assert f'"{lane}":' in gates
    assert '"informational_only": True' in source


def test_adversarial_masks_exercise_the_strided_loop_tail():
    """At least one mask must carry more live rows than the M32 grid."""
    totals = {name: sum(counts) for name, counts in contract.ADVERSARIAL_MASKS}
    assert all(len(counts) == 32 for _, counts in contract.ADVERSARIAL_MASKS)
    assert any(total > 32 * 8 for total in totals.values())
    assert totals["zero_all_experts"] == 0


def test_ceiling_probe_is_labelled_a_control_not_a_candidate():
    source = ast.unparse(_function(CEILING, "run"))
    assert '"role": \'diagnostic_ceiling_control\'' in source or (
        "diagnostic_ceiling_control" in source
    )
    assert "not_a_candidate" in source
    assert ceiling.REGION_WIN_FLOOR == 1.03


def test_sub_floor_series_is_rejected_by_the_shared_estimator():
    """A series whose weakest estimator misses 1.03 must not read as a pass."""
    raw = []
    for index in range(4):
        order = "AB" if index % 2 == 0 else "BA"
        raw.append({"order": order, "implementation": "reference", "latency_ms": 1.02})
        raw.append({"order": order, "implementation": "candidate", "latency_ms": 1.00})
    estimates = contract._estimates(raw)
    assert estimates["pooled_speedup"] < contract.GRAPH_WIN_FLOOR
    series = [{"performance_estimates": estimates}]
    assert contract._worst(series) < contract.GRAPH_WIN_FLOOR
