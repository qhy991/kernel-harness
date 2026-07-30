"""CPU-only contracts for the graph-only FlashMLA sparse-decode dispatch.

Round 2 of the ``dsa_decode_attn`` hotspot inherits the graph-only discipline
the earlier FlashMLA rounds established (SGLang ``d7fe89a71`` lineage): outside
CUDA-graph capture the hotspot spec declines and the stock kernel runs with zero
provider launches, because the API-v1 Python provider path adds a fixed per-call
host tax that makes the eager containing-region gate arithmetically unreachable
even for a zero-cost guard.  This worktree's SGLang tree did not carry that
dispatch, so the round adds it; these contracts pin it fail-closed on CPU before
any GPU lease is spent.
"""

from __future__ import annotations

import ast
from pathlib import Path

SGLANG_ROOT = Path(
    "/home/qinhaiyan/glm52-hotspot-goal-runs/worktrees/dsa-decode-attn/sglang"
)
DISPATCH = SGLANG_ROOT / "python/sglang/srt/layers/glm52_opt/dispatch.py"
REGISTRY = SGLANG_ROOT / "python/sglang/srt/layers/glm52_opt/registry.py"
CONFIG = SGLANG_ROOT / "python/sglang/srt/layers/glm52_opt/config.py"

FLASHMLA_GRAPH_ONLY_ENV = "SGLANG_GLM52_FLASHMLA_GRAPH_ONLY"


def _function(path: Path, name: str) -> ast.FunctionDef:
    tree = ast.parse(path.read_text())
    return next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == name
    )


def _hotspot_graph_only_ops() -> set[str]:
    tree = ast.parse(REGISTRY.read_text())
    table = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id == "_HOTSPOT_DECODE"
    )
    ops = set()
    for key, value in zip(table.value.keys, table.value.values):
        for keyword in value.keywords:
            if keyword.arg == "graph_only" and keyword.value.value is True:
                ops.add(key.value)
    return ops


def test_dsa_decode_attn_hotspot_spec_declares_graph_only():
    assert "dsa_decode_attn" in _hotspot_graph_only_ops()


def test_flashmla_graph_only_env_is_registered_and_mapped():
    source = CONFIG.read_text()
    # Unknown SGLANG_GLM52_* names are rejected by the env allowlist, so the
    # override must be registered as well as mapped.
    assert f'"{FLASHMLA_GRAPH_ONLY_ENV}"' in source
    tree = ast.parse(source)
    mapping = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(t, ast.Name) and t.id == "_GRAPH_ONLY_ENV_BY_OP"
            for t in node.targets
        )
    )
    by_op = {k.value: v.value for k, v in zip(mapping.value.keys, mapping.value.values)}
    assert by_op["dsa_decode_attn"] == FLASHMLA_GRAPH_ONLY_ENV


def test_flashmla_graph_only_decline_precedes_abi_guard_and_launch():
    """The eager decline must not run the ABI guard or launch the provider."""
    source = DISPATCH.read_text()
    fn = _function(DISPATCH, "try_dispatch_flashmla_sparse_decode")
    body = ast.get_source_segment(source, fn)
    assert body is not None
    decline = body.index("_graph_only_declines(spec)")
    assert decline < body.index("_flashmla_hotspot_abi_matches(")
    assert decline < body.index("run_flashmla_sparse_decode(")


def test_flashmla_dispatch_returns_none_on_graph_only_decline():
    """Declining returns None so the caller falls back to stock, not a tensor."""
    source = DISPATCH.read_text()
    fn = _function(DISPATCH, "try_dispatch_flashmla_sparse_decode")
    body = ast.get_source_segment(source, fn)
    assert body is not None
    tail = body[body.index("_graph_only_declines(spec)") :]
    # The decline branch's own body, up to the next dedented statement.
    branch = tail[: tail.index("if not _flashmla_hotspot_abi_matches(")]
    assert "return None" in branch
    assert "_record_miss(" in branch


def test_graph_only_declines_requires_capture_and_spec_flag():
    """Shared helper stays fail-closed: no capture -> decline for graph_only."""
    source = DISPATCH.read_text()
    fn = _function(DISPATCH, "_graph_only_declines")
    body = ast.get_source_segment(source, fn)
    assert body is not None
    assert "spec.graph_only" in body
    assert "config.graph_only_enabled(spec.op)" in body
    assert "not _is_cuda_graph_capturing()" in body
