"""CPU-only contracts for the graph-only decode q_b_proj fixed-N/K dispatch."""

from __future__ import annotations

import ast
from pathlib import Path

from serving_native import q_b_graph_only_gpu_contract as contract

SGLANG_ROOT = Path(
    "/home/qinhaiyan/glm52-hotspot-goal-runs/worktrees/moe-w2-decode/sglang"
)
DISPATCH = SGLANG_ROOT / "python/sglang/srt/layers/glm52_opt/dispatch.py"
REGISTRY = SGLANG_ROOT / "python/sglang/srt/layers/glm52_opt/registry.py"
CONFIG = SGLANG_ROOT / "python/sglang/srt/layers/glm52_opt/config.py"


def _function(path: Path, name: str) -> ast.FunctionDef:
    tree = ast.parse(path.read_text())
    return next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )


def test_q_b_e2e_spec_declares_graph_only():
    """q_b_proj is a graph-only fixed-N/K E2E decode spec (alongside o_proj)."""
    source = REGISTRY.read_text()
    tree = ast.parse(source)
    e2e = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id == "_E2E_DECODE"
    )
    graph_only_ops = set()
    q_b_spec = None
    for key, value in zip(e2e.value.keys, e2e.value.values):
        specced = {kw.arg: kw.value for kw in value.keywords}
        for arg, node in specced.items():
            if arg == "graph_only" and getattr(node, "value", None) is True:
                graph_only_ops.add(key.value)
        if key.value == "q_b_proj":
            q_b_spec = specced
    assert "q_b_proj" in graph_only_ops
    # o_proj + q_b_proj are the graph-only fixed-N/K E2E decode candidates.
    assert graph_only_ops == {"o_proj", "q_b_proj"}
    assert q_b_spec is not None
    assert q_b_spec["n"].value == 16384
    assert q_b_spec["k"].value == 2048
    assert q_b_spec["implementation"].value == "fixed_nk"
    assert q_b_spec["profiler_name"].value == "infini_kernel_glm52_attn_q_b_decode_nk"


def test_fp8_gemm_graph_only_decline_precedes_abi_and_miss_accounting():
    """The generic eager decline must not launch, hash, or take the hit/miss lock."""
    source = DISPATCH.read_text()
    dispatch_fn = _function(DISPATCH, "try_dispatch_fp8_gemm")
    body = ast.get_source_segment(source, dispatch_fn)
    assert body is not None
    decline = body.index("_graph_only_declines(spec)")
    assert decline < body.index("_fixed_nk_abi_matches(")
    assert decline < body.index("run_fp8_gemm(")
    tail = body[decline : decline + 80]
    assert "return None" in tail
    assert "_record_miss" not in tail


def test_q_b_graph_only_env_registered_and_defaults_on():
    source = CONFIG.read_text()
    assert '"SGLANG_GLM52_Q_B_PROJ_GRAPH_ONLY",' in source
    assert '"q_b_proj": "SGLANG_GLM52_Q_B_PROJ_GRAPH_ONLY"' in source
    # q_b is explicit-only (never in the archived default e2e set).
    assert '"q_b_proj"' in source
    resolver = ast.get_source_segment(source, _function(CONFIG, "graph_only_enabled"))
    assert resolver is not None
    assert 'os.environ.get(key, "1")' in resolver


def test_gpu_contract_audits_every_plan_gate():
    src = Path(contract.__file__).read_text()
    audit_src = ast.get_source_segment(src, _function(Path(contract.__file__), "audit"))
    assert audit_src is not None
    # Plan-required gates A-G are hard audit failures.
    for tag in ("A:", "B:", "C:", "D:", "E:", "F:", "G:"):
        assert tag in audit_src
    # The performance gate must be the plan's 1.03 graph floor.
    assert "GRAPH_WIN_FLOOR" in audit_src
    # H (eager identity) is NOT a plan gate: the plan permits eager
    # stock-fallback under graph-only. It must be reported informationally and
    # never hard-fail the run.
    assert "H:" not in audit_src
    notes_src = ast.get_source_segment(
        src, _function(Path(contract.__file__), "eager_lane_notes")
    )
    assert notes_src is not None
    assert "expected eager" in notes_src


def test_contract_floors_are_the_plan_values():
    assert contract.GRAPH_WIN_FLOOR == 1.03
    assert 0.9 < contract.IDENTITY_LANE_FLOOR < 1.0
    assert contract.N == 16384 and contract.K == 2048
    assert contract.M_VALUES == (16, 32)
    assert contract.CANDIDATE_NVTX_SYMBOL == "infini_kernel_glm52_attn_q_b_decode_nk"
    assert contract.GRAPH_ONLY_ENV == "SGLANG_GLM52_Q_B_PROJ_GRAPH_ONLY"


def test_audit_flags_a_sub_floor_graph_series():
    """A synthetic sub-1.03 graph-region series must fail the audit."""

    def series(ratio):
        raw = []
        for i in range(4):
            order = "AB" if i % 2 == 0 else "BA"
            names = ("reference", "candidate") if order == "AB" else ("candidate", "reference")
            lat = {"reference": ratio, "candidate": 1.0}
            for name in names:
                raw.append({"order": order, "implementation": name, "latency_ms": lat[name]})
        return {"performance_estimates": contract._estimates(raw)}

    good = [series(1.10) for _ in range(3)]
    bad = [series(1.10), series(1.01), series(1.10)]  # one series below floor
    ok_m = {
        "x_scale_dtype": "torch.int32",
        "A_eager_graph_only_declines": {"returned_none": True, "hit_delta": 0},
        "B_eager_diagnostic_selects": {"returned_tensor": True, "hit_delta": 1},
        "C_candidate_leaf_graph": {"kernel_node_count": 1, "forbidden_nodes": []},
        "C_candidate_differs_from_stock": True,
        "D_capture_identical_on_off": {"a": True, "b": True},
        "E_eager_max_abs_err": 0.0,
        "E_graph_max_abs_err": 0.0,
        "G_region_max_abs_err": 0.0,
        "F_graph_leaf_series": good,
        "G_graph_region_series": good,
        "H_eager_identity_series": good,
    }
    base = {
        "gpu_uuid": "GPU-test",
        "deepgemm_scale_ue8m0": True,
        "by_m": {"16": ok_m},
    }
    assert contract.audit(base) == []
    import copy

    broken = copy.deepcopy(base)
    broken["by_m"]["16"]["G_graph_region_series"] = bad
    fails = contract.audit(broken)
    assert any("G: graph-region series 1" in f for f in fails), fails
