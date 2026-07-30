"""CPU-only contracts for the decode index-score identity round.

These run with no GPU and no leased device.  They pin the frozen ABI, prove the
kernel fork is a *mechanical* derivative of the installed DeepGEMM header (so
the candidate cannot silently drift from production stock), and pin the bounded
identity budget the plan allows.
"""

from __future__ import annotations

import ast
import hashlib
import subprocess
import sys
from pathlib import Path

from serving_native import index_score_decode_fixture as fixture
from serving_native import index_score_fork_kernel as fork

HERE = Path(__file__).resolve().parent
FORKED_HEADER = HERE / "infini_kernel_glm52_index_score_kernel.cuh"
CANDIDATE_CU = HERE / "index_score_candidate.cu"
PROBE_CU = HERE / "index_score_launch_floor.cu"


def _installed_header() -> Path:
    import importlib.util

    spec = importlib.util.find_spec("deep_gemm")
    assert spec is not None and spec.origin, "deep_gemm must be importable"
    return Path(spec.origin).parent / "include" / fork.HEADER


# ------------------------------------------------------------------ frozen ABI
def test_frozen_abi_matches_the_2026_07_23_indexer_campaign():
    abi = fixture.frozen_abi()
    assert abi["index_heads"] == 32
    assert abi["index_head_dim"] == 128
    assert abi["context"] == 8192
    assert abi["page_size"] == 64
    assert abi["index_topk"] == 2048
    assert abi["next_n"] == 1
    assert abi["clean_logits"] is False
    assert abi["head_dim_with_sf"] == 132
    assert abi["m_values"] == [16, 32]


def test_fixture_locks_the_decode_buckets():
    assert fixture.M_VALUES == (16, 32)
    assert fixture.PAGES_PER_SEQUENCE == 128
    # A compact page-64 table over 8192 tokens is exactly 128 pages per row.
    assert fixture.PAGES_PER_SEQUENCE * fixture.PAGE_SIZE == fixture.CONTEXT


def test_fixture_rejects_unlocked_buckets_unless_explicitly_diagnostic():
    signature = ast.parse(
        Path(fixture.__file__).read_text()
    )
    build = next(
        node
        for node in ast.walk(signature)
        if isinstance(node, ast.FunctionDef) and node.name == "build_inputs"
    )
    names = {arg.arg for arg in build.args.kwonlyargs}
    assert {"sm_count", "context", "allow_unlocked"} <= names
    # The guard must be present, not just the parameter.
    assert "unlocked decode bucket" in Path(fixture.__file__).read_text()


# ------------------------------------------------------------- mechanical fork
def test_fork_regenerates_byte_identically_from_the_installed_header():
    """The checked-in fork must be exactly what the generator produces now."""
    tmp = HERE / ".fork_check.cuh"
    try:
        subprocess.run(
            [sys.executable, str(HERE / "index_score_fork_kernel.py"), "--out", str(tmp)],
            capture_output=True,
            check=True,
        )
        assert tmp.read_text() == FORKED_HEADER.read_text(), (
            "the committed fork is stale; rerun index_score_fork_kernel.py"
        )
    finally:
        tmp.unlink(missing_ok=True)


def test_fork_records_the_exact_stock_source_digest():
    digest = hashlib.sha256(_installed_header().read_bytes()).hexdigest()
    assert digest in FORKED_HEADER.read_text(), (
        "the fork banner must name the stock header it was derived from"
    )


def test_every_fork_edit_anchor_is_unique_in_stock():
    """A silently-unmatched anchor would let the fork drift from stock."""
    text = _installed_header().read_text()
    start = text.find(fork.REGION_START)
    end = text.find(fork.REGION_END)
    assert 0 <= start < end
    region = text[start:end]
    for description, anchor, _ in fork.EDITS:
        assert region.count(anchor) == 1, f"anchor for {description!r} is not unique"


def test_fork_changes_only_the_tmem_load_schedule():
    """Identity 2 is the only device-code difference; identity 1 is call-site."""
    body_edits = [e for e in fork.EDITS if "IDENTITY 2" in e[2]]
    assert len(body_edits) == 1
    forked = FORKED_HEADER.read_text()
    assert "kFusedTmemLoad" in forked
    assert "infini_kernel_glm52_index_score_core_impl" in forked
    # The stock two-load path must survive for every other head count.
    assert forked.count("tmem_load_no_fence(cute::Int<kNumHeads / 2>{}") == 4


# --------------------------------------------------------- identity budget / ABI
def test_at_most_two_identities_plus_a_neutral_control():
    from serving_native import index_score_graph_only_gpu_contract as contract

    labels = [label for label, _, _ in contract.VARIANTS]
    assert labels[0] == "control_stock_device_code"
    control = contract.VARIANTS[0]
    assert control[1] is False and control[2] is False, (
        "the control must reproduce stock device code through the candidate host path"
    )
    switches = {"fixed_strides", "fused_tmem_load"}
    assert len(switches) <= 2, "the plan allows at most two identities"
    # Every non-control variant is a combination of exactly those two switches.
    assert {(f, t) for _, f, t in contract.VARIANTS} == {
        (False, False),
        (True, False),
        (False, True),
        (True, True),
    }


def test_candidate_kernel_symbol_uses_the_required_infini_kernel_prefix():
    from serving_native import index_score_graph_only_gpu_contract as contract

    assert contract.CANDIDATE_SYMBOL.startswith("infini_kernel")
    source = CANDIDATE_CU.read_text()
    assert f"void {contract.CANDIDATE_SYMBOL}(" in source


def test_candidate_pins_the_frozen_abi_constants():
    source = CANDIDATE_CU.read_text()
    for needle in (
        "constexpr uint32_t kNumHeads = 32;",
        "constexpr uint32_t kHeadDim = 128;",
        "constexpr uint32_t kPageKV = 64;",
        "constexpr uint32_t kTokensPerRequest = 1;",
        "constexpr uint32_t kSplitKV = 256;",
        "constexpr uint32_t kLogitsStride = 8192;",
        "constexpr uint32_t kBlockTableStride = 128;",
    ):
        assert needle in source, f"missing frozen-ABI constant: {needle}"


def test_candidate_fails_closed_on_the_fixed_stride_precondition():
    """Identity 1 bakes in strides, so it must reject any other layout."""
    source = CANDIDATE_CU.read_text()
    assert "fixed-stride identity requires logits_stride == " in source
    assert source.count("TORCH_CHECK") >= 12, "the ABI must fail closed, not assume"


def test_contract_requires_both_leaf_and_region_at_the_inherited_floor():
    from serving_native import index_score_graph_only_gpu_contract as contract

    assert contract.GRAPH_WIN_FLOOR == 1.03
    source = Path(contract.__file__).read_text()
    assert '"graph_leaf"' in source and '"graph_region"' in source
    assert "min_order_balanced" in source, "the gate must use the worst series"


# ------------------------------------------------------------- probe honesty
def test_probes_are_labelled_as_diagnostics_and_never_as_candidates():
    for path in (PROBE_CU,):
        text = path.read_text()
        assert "Diagnostic" in text or "diagnostic" in text
        assert "never a candidate" in text or "nothing here is a" in text
