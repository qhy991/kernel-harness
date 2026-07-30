"""CPU-only contracts for the graph-only PREFILL o_proj fixed-N/K dispatch.

Mirrors the decode contract but pins the o-proj-prefill worktree and asserts the
prefill registration + the split integrity/win-gate audit that yields an honest
no-replacement when the compute-bound prefill leaf is device-neutral.
"""

from __future__ import annotations

import ast
import copy
from pathlib import Path

from serving_native import o_proj_prefill_graph_only_gpu_contract as contract
from serving_native.moe_w2_graph_only_gpu_contract import _estimates

SGLANG_ROOT = Path(
    "/home/qinhaiyan/glm52-hotspot-goal-runs/worktrees/o-proj-prefill/sglang"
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


def _dict_entry_kwargs(source: str, dict_name: str, key: str) -> dict:
    """Return {kw: literal} for one KernelSpec in a module-level dict literal."""
    tree = ast.parse(source)
    node = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.AnnAssign)
        and isinstance(n.target, ast.Name)
        and n.target.id == dict_name
    )
    for k, v in zip(node.value.keys, node.value.values):
        if k.value == key:
            out = {}
            for kw in v.keywords:
                try:
                    out[kw.arg] = ast.literal_eval(kw.value)
                except Exception:
                    out[kw.arg] = kw.value
            return out
    raise KeyError(f"{key} not in {dict_name}")


def test_prefill_o_proj_registered_graph_only_fixed_nk():
    kw = _dict_entry_kwargs(REGISTRY.read_text(), "_E2E_PREFILL", "o_proj")
    assert kw["phase"] == "prefill"
    assert kw["kind"] == "fp8_gemm"
    assert kw["implementation"] == "fixed_nk"
    assert kw["graph_only"] is True
    assert kw["m_values"] == (2048, 4096)
    assert kw["n"] == 6144 and kw["k"] == 16384
    assert kw["profiler_name"] == "infini_kernel_glm52_attn_o_prefill_nk"


def test_decode_o_proj_spec_unchanged_by_prefill_addition():
    """Decode must not be regressed: its spec stays graph_only fixed-N/K at its
    own buckets with the decode profiler symbol."""
    kw = _dict_entry_kwargs(REGISTRY.read_text(), "_E2E_DECODE", "o_proj")
    assert kw["graph_only"] is True
    assert kw["implementation"] == "fixed_nk"
    assert kw["m_values"] == (16, 32)
    assert kw["profiler_name"] == "infini_kernel_glm52_attn_o_decode_nk"


def test_fp8_gemm_graph_only_decline_precedes_abi_and_miss_accounting():
    """The generic eager decline (shared by decode + prefill) must not launch,
    hash, or take the hit/miss lock."""
    source = DISPATCH.read_text()
    body = ast.get_source_segment(source, _function(DISPATCH, "try_dispatch_fp8_gemm"))
    assert body is not None
    decline = body.index("_graph_only_declines(spec)")
    assert decline < body.index("_fixed_nk_abi_matches(")
    assert decline < body.index("run_fp8_gemm(")
    tail = body[decline : decline + 80]
    assert "return None" in tail
    assert "_record_miss" not in tail


def test_o_proj_graph_only_env_shared_across_phases():
    source = CONFIG.read_text()
    assert '"SGLANG_GLM52_O_PROJ_GRAPH_ONLY",' in source
    assert '"o_proj": "SGLANG_GLM52_O_PROJ_GRAPH_ONLY"' in source
    resolver = ast.get_source_segment(source, _function(CONFIG, "graph_only_enabled"))
    assert resolver is not None
    assert 'os.environ.get(key, "1")' in resolver


def test_contract_locks_the_plan_values():
    assert contract.GRAPH_WIN_FLOOR == 1.03
    assert contract.N == 6144 and contract.K == 16384
    assert contract.M_VALUES == (2048, 4096)
    assert contract.DECODE_NONREG_M == 16
    assert contract.CANDIDATE_NVTX_SYMBOL == "infini_kernel_glm52_attn_o_prefill_nk"
    # Diagnostic crossover Ms straddle the ~M=281 memory/compute crossover.
    assert min(contract.CROSSOVER_MS) < 512 < max(contract.M_VALUES)


def test_audit_splits_integrity_from_win_gate():
    src = Path(contract.__file__).read_text()
    audit_src = ast.get_source_segment(src, _function(Path(contract.__file__), "audit"))
    assert audit_src is not None
    # Integrity vs win gate are distinct outputs; correctness + decode-nonreg are
    # integrity, F/G floor is the disposition (win) gate.
    assert "integrity_failures" in audit_src and "win_gate_met" in audit_src
    assert "decode-nonreg" in audit_src
    for tag in ("A:", "B:", "C:", "D:", "E:"):
        assert tag in audit_src
    assert "GRAPH_WIN_FLOOR" in audit_src


def _series(ratio: float) -> dict:
    raw = []
    for i in range(4):
        order = "AB" if i % 2 == 0 else "BA"
        names = ("reference", "candidate") if order == "AB" else ("candidate", "reference")
        lat = {"reference": ratio, "candidate": 1.0}
        for name in names:
            raw.append({"order": order, "implementation": name, "latency_ms": lat[name]})
    return {"performance_estimates": _estimates(raw)}


def _prefill_m(m: int, leaf: float, region: float) -> dict:
    return {
        "x_scale_dtype": "torch.int32",
        "x_scale_stride": [1, m],
        "A_eager_graph_only_declines": {"returned_none": True, "hit_delta": 0},
        "B_eager_diagnostic_selects": {"returned_tensor": True, "hit_delta": 1},
        "C_candidate_leaf_graph": {"kernel_node_count": 1, "forbidden_nodes": []},
        "C_candidate_differs_from_stock": True,
        "D_capture_identical_on_off": {"a": True, "b": True},
        "E_eager_max_abs_err": 0.0,
        "E_graph_max_abs_err": 0.0,
        "G_region_max_abs_err": 0.0,
        "F_graph_leaf_series": [_series(leaf)] * 3,
        "G_graph_region_series": [_series(region)] * 3,
    }


def _decode_nonreg(win: float) -> dict:
    return {
        "m": 16,
        "max_abs_err": 0.0,
        "candidate_differs_from_stock": True,
        "kernel_node_count": 1,
        "leaf_obs": win,
        "leaf_series": [_series(win)] * 3,
    }


def _base(leaf: float, region: float, decode_win: float = 1.39) -> dict:
    return {
        "gpu_uuid": "GPU-test",
        "deepgemm_scale_ue8m0": True,
        "by_m": {
            "2048": _prefill_m(2048, leaf, region),
            "4096": _prefill_m(4096, leaf, region),
        },
        "decode_nonreg": _decode_nonreg(decode_win),
    }


def test_neutral_prefill_is_no_replacement_not_invalid():
    """The expected honest outcome: valid measurement, leaf/region ~1.00 → the
    disposition is no-replacement (NOT an invalid/broken run)."""
    a = contract.audit(_base(1.00, 1.00))
    assert a["integrity_failures"] == []
    assert a["win_gate_met"] is False
    assert contract._disposition(a) == "no-replacement"


def test_winning_prefill_would_be_candidate():
    a = contract.audit(_base(1.10, 1.10))
    assert a["integrity_failures"] == []
    assert a["win_gate_met"] is True
    assert contract._disposition(a) == "external-acceptance-candidate"


def test_decode_regression_is_invalid():
    a = contract.audit(_base(1.00, 1.00, decode_win=0.95))
    assert any("decode-nonreg" in f for f in a["integrity_failures"])
    assert contract._disposition(a) == "invalid"


def test_non_bit_exact_is_invalid():
    broken = _base(1.00, 1.00)
    broken["by_m"]["2048"]["E_graph_max_abs_err"] = 0.5
    a = contract.audit(broken)
    assert any("!= stock" in f for f in a["integrity_failures"])
    assert contract._disposition(a) == "invalid"


def test_one_below_floor_series_blocks_the_win_gate():
    """A single sub-floor leaf series is enough to withhold the win gate."""
    partial = _base(1.10, 1.10)
    partial["by_m"]["4096"]["F_graph_leaf_series"] = [
        _series(1.10),
        _series(1.01),
        _series(1.10),
    ]
    a = contract.audit(partial)
    assert a["integrity_failures"] == []
    assert a["win_gate_met"] is False
    assert any("M4096 leaf series 1" in n for n in a["win_notes"])
