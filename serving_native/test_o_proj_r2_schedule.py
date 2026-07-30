"""CPU contracts for the round-2 decode o_proj DeepGEMM schedule.

Round 1 accepted `compiled_dims="nk"` on DeepGEMM's *default* launch-SM count
(148 on a B200).  Round 2's hypothesis is about the **schedule** that default
picks, so these tests pin the two things that must be true before a GPU lease is
worth spending:

1. the CPU transcription of DeepGEMM's SM100 layout heuristic reproduces the
   layout the round-1 evidence actually observed on device, and
2. an odd ``num_sms`` selects the 96-tile / single-weight-sweep layout at both
   decode M buckets.

Run CPU-only (no CUDA):

    CUDA_VISIBLE_DEVICES="" pytest -q serving_native/test_o_proj_r2_schedule.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from serving_native.o_proj_sm100_layout_model import (  # noqa: E402
    O_PROJ_K,
    O_PROJ_N,
    NumSmsNotAllowed,
    decode_sm100_gemm_symbol,
    layout_matches_symbol,
    o_proj_layout,
    reachable_layouts,
    select_layout,
    validate_num_sms,
    weight_sweeps,
)

R1_EVIDENCE = Path(
    "/home/qinhaiyan/glm52-hotspot-goal-runs/tasks/fp8_o_proj_decode_ptx_r1/"
    "evidence/gpu_contract_r1.json"
)

# Template arguments decoded from the round-1 evidence's captured CUDA-graph GEMM
# node (tasks/fp8_o_proj_decode_ptx_r1/evidence/gpu_contract_r1.json,
# by_m/*/C_candidate_leaf_graph/gemm_identities[0]/kernel):
#
#   sm100_fp8_fp4_gemm_1d1d_impl<Major::K, Major::K, 128,128,128,
#       0, 6144, 16384,            <- SHAPE_M/N/K (compiled_dims="nk")
#       16, 128, 128,              <- BLOCK_M, BLOCK_N, BLOCK_K
#       1, 128,128,128, 12,        <- NUM_GROUPS, swizzles, NUM_STAGES
#       128,128, 2, true, 148,     <- threads, NUM_MULTICAST, on_A, NUM_SMS
#       true, ...>                 <- SWAP_AB
#
# and the same report's "smem 230188 B".
R1_DEVICE_OBSERVED = {
    "block_m": 16,
    "block_n": 128,
    "block_k": 128,
    "num_stages": 12,
    "cluster_size": 2,
    "swap_ab": True,
    "smem_size": 230188,
}
R1_NUM_SMS = 148  # B200 multiProcessorCount, DeepGEMM's default


@pytest.mark.parametrize("m", [16, 32])
def test_model_reproduces_round1_device_layout(m: int) -> None:
    """The CPU model must match the layout r1 actually captured on a B200."""
    sel = o_proj_layout(m, R1_NUM_SMS)
    assert sel.layout.block_m == R1_DEVICE_OBSERVED["block_m"]
    assert sel.layout.block_n == R1_DEVICE_OBSERVED["block_n"]
    assert sel.layout.block_k == R1_DEVICE_OBSERVED["block_k"]
    assert sel.num_stages == R1_DEVICE_OBSERVED["num_stages"]
    assert sel.layout.cluster_size == R1_DEVICE_OBSERVED["cluster_size"]
    assert sel.layout.swap_ab is R1_DEVICE_OBSERVED["swap_ab"]
    # Independent cross-check: shared memory is derived from a different part of
    # the heuristic than the block sizes, and r1 reported it from the device.
    assert sel.smem_size == R1_DEVICE_OBSERVED["smem_size"]


def test_round1_schedule_reads_the_weight_twice_at_m32() -> None:
    """The r1 layout costs a second full weight sweep at M=32 but not M=16.

    This is the round-2 opening: BLOCK_M=16 splits M=32 into two tile rows, and
    each row loads its own copy of every BLOCK_N weight slice (the 2-CTA cluster
    shares no weight bytes -- the FP8 kernel hard-codes num_tma_multicast=1).
    """
    assert weight_sweeps(o_proj_layout(16, R1_NUM_SMS), 16) == 1
    assert weight_sweeps(o_proj_layout(32, R1_NUM_SMS), 32) == 2


@pytest.mark.parametrize("m", [16, 32])
@pytest.mark.parametrize("num_sms", [97, 111, 147])
def test_odd_num_sms_would_flip_the_layout_but_is_illegal(m: int, num_sms: int) -> None:
    """The tempting lever, and why it does not exist.

    The layout *comparator* would fall to BLOCK_M=32/BLOCK_N=64 (96 tiles, one
    weight sweep at both M) if a 2-CTA cluster could be disqualified by
    ``num_sms % (cluster_m*cluster_n) != 0``.  But DeepGEMM asserts
    ``num_sms % 2 == 0`` in ``GemmDesc::check_validity`` *before* enumerating any
    layout, so no odd value ever reaches the comparator.  Confirmed on device:
    ``set_num_sms(147)`` aborts with
    ``Assertion error (heuristics/config.hpp:47): num_sms % 2 == 0``.
    """
    hypothetical = o_proj_layout(m, num_sms)  # comparator-only, no validity check
    assert (hypothetical.layout.block_m, hypothetical.layout.block_n) == (32, 64)
    assert hypothetical.num_blocks == 96 and weight_sweeps(hypothetical, m) == 1

    with pytest.raises(NumSmsNotAllowed, match="num_sms % 2 == 0"):
        o_proj_layout(m, num_sms, enforce_validity=True)


@pytest.mark.parametrize("m", [16, 32])
def test_no_legal_num_sms_beats_round1_tile_count(m: int) -> None:
    """The decisive negative result for the schedule lever.

    Every legal (even, in-range) ``num_sms`` is enumerated.  At M=16 none of them
    reaches more than the 48 tiles round 1 already uses, so the round-1 layout is
    the tile-count maximum and no ``set_num_sms`` candidate can move M=16 at all.
    """
    r1_tiles = o_proj_layout(m, R1_NUM_SMS, enforce_validity=True).num_blocks
    best = max(sel.num_blocks for sel in reachable_layouts(m).values())
    if m == 16:
        assert r1_tiles == 48 and best == 48
    else:
        # M=32's round-1 layout is already the tile maximum too -- but it pays
        # for those tiles with a second weight sweep.
        assert r1_tiles == 96 and best == 96


def test_only_reachable_improvement_is_m32_single_sweep() -> None:
    """What the legal knob *can* do: halve M=32's weight traffic, M=16 untouched.

    num_sms <= 94 makes the 96-tile clustered layout multi-wave, so BLOCK_M
    becomes 32 and M=32 drops from two weight sweeps to one -- at the cost of
    halving its tiles.  M=16 is unaffected, which is exactly why this cannot
    clear a gate that requires >=1.03 at both decode buckets.
    """
    m32_94 = o_proj_layout(32, 94, enforce_validity=True)
    assert (m32_94.layout.block_m, m32_94.layout.block_n) == (32, 128)
    assert m32_94.num_blocks == 48 and weight_sweeps(m32_94, 32) == 1

    m16_94 = o_proj_layout(16, 94, enforce_validity=True)
    m16_r1 = o_proj_layout(16, R1_NUM_SMS, enforce_validity=True)
    for field in ("block_m", "block_n", "cluster_size", "swap_ab"):
        assert getattr(m16_94.layout, field) == getattr(m16_r1.layout, field)
    assert m16_94.num_stages == m16_r1.num_stages
    assert m16_94.num_blocks == m16_r1.num_blocks == 48


def test_num_sms_validity_contract() -> None:
    """Both descriptor-level constraints DeepGEMM enforces."""
    validate_num_sms(148)
    validate_num_sms(94)
    with pytest.raises(NumSmsNotAllowed, match="odd"):
        validate_num_sms(147)
    with pytest.raises(NumSmsNotAllowed, match="multiProcessorCount"):
        validate_num_sms(150)
    with pytest.raises(NumSmsNotAllowed):
        validate_num_sms(0)


def test_model_is_shape_general_not_hardcoded() -> None:
    """Guard against the model degenerating into a lookup table for one shape."""
    # A large-M prefill-ish shape must not report the tiny-M decode layout.
    sel = select_layout(m=4096, n=O_PROJ_N, k=O_PROJ_K, num_sms=148)
    assert sel.layout.block_m >= 64
    assert sel.num_waves >= 1


# --- mangled-symbol decoder, validated against recorded r1 device evidence --


def _r1_symbols() -> dict[str, str]:
    import json

    if not R1_EVIDENCE.is_file():
        pytest.skip(f"round-1 evidence not present: {R1_EVIDENCE}")
    data = json.loads(R1_EVIDENCE.read_text())
    out: dict[str, str] = {}
    for m_key, ev in data["by_m"].items():
        for lane in ("C_candidate_leaf_graph", "C_stock_leaf_graph"):
            ids = ev[lane]["gemm_identities"]
            assert len(ids) == 1, f"{m_key}/{lane}: expected one GEMM node"
            out[f"{m_key}/{lane}"] = ids[0]["kernel"]
    return out


def test_decoder_reproduces_r1_device_symbols() -> None:
    """The decoder must be validated on real recorded symbols, not just synthetic.

    Round 1 captured both arms' GEMM nodes on a B200; decoding them must yield
    exactly the layout the CPU model predicts for num_sms=148, and must show the
    two arms differing *only* in the baked N/K shape immediates.
    """
    symbols = _r1_symbols()
    assert symbols, "round-1 evidence contained no GEMM identities"
    for key, symbol in symbols.items():
        m = int(key.split("/")[0])
        decoded = decode_sm100_gemm_symbol(symbol)
        assert layout_matches_symbol(o_proj_layout(m, R1_NUM_SMS), decoded) == [], key
        assert decoded["block_k"] == 128
        assert decoded["is_multicast_on_a"] is True
        # compiled_dims is the *only* candidate/stock difference in round 1.
        if "candidate" in key:
            assert (decoded["shape_n"], decoded["shape_k"]) == (O_PROJ_N, O_PROJ_K)
        else:
            assert (decoded["shape_n"], decoded["shape_k"]) == (0, 0)
        assert decoded["shape_m"] == 0  # compiled_dims never included 'm' in r1


def test_decoder_rejects_foreign_and_truncated_symbols() -> None:
    with pytest.raises(ValueError, match="not an SM100 fp8 1d1d GEMM symbol"):
        decode_sm100_gemm_symbol("_Z9someothervoid")
    with pytest.raises(ValueError, match="unsigned template literals"):
        decode_sm100_gemm_symbol("sm100_fp8_fp4_gemm_1d1d_implLj128ELj128E")


def test_layout_matches_symbol_reports_mismatch() -> None:
    """A wrong-layout device kernel must be reported, not silently accepted."""
    symbols = _r1_symbols()
    symbol = next(s for k, s in symbols.items() if "candidate" in k)
    decoded = decode_sm100_gemm_symbol(symbol)
    # The round-2 prediction (96-tile, cluster-free) must NOT match the r1 kernel.
    mismatches = layout_matches_symbol(o_proj_layout(16, 147), decoded)
    assert mismatches, "decoder failed to distinguish the r2 layout from r1's"
    assert any("block_n" in m for m in mismatches)


# --- SGLang-side schedule wiring (import-only; no CUDA) ---------------------


def _config_module():
    pytest.importorskip("sglang")
    from sglang.srt.layers.glm52_opt import config as cfg

    return cfg


def test_schedule_table_matches_the_declared_r2_identities(monkeypatch) -> None:
    cfg = _config_module()
    assert set(cfg._O_PROJ_DECODE_SCHEDULES) == {"nk148", "bn64", "nk94"}
    # nk148 must be the frozen round-1 candidate: DeepGEMM's own num_sms,
    # the stock comparator's layout, no forked descriptor bit.
    assert cfg._O_PROJ_DECODE_SCHEDULES["nk148"] == (None, "nk", False)
    # bn64 is the round-2 identity: same fixed dims and same launch-SM count,
    # so the *only* difference from the denominator is the forced layout.
    assert cfg._O_PROJ_DECODE_SCHEDULES["bn64"] == (None, "nk", True)
    # nk94 is the best the stock package can do; it is a reference point, and
    # it must not smuggle in the fork.
    assert cfg._O_PROJ_DECODE_SCHEDULES["nk94"] == (94, "nk", False)


def test_only_one_schedule_uses_the_forked_layout() -> None:
    """The plan allows <=2 new identities; only bn64 is one."""
    cfg = _config_module()
    forked = [n for n, v in cfg._O_PROJ_DECODE_SCHEDULES.items() if v[2]]
    assert forked == ["bn64"]
    assert len(forked) <= 2


def test_every_schedule_num_sms_is_legal() -> None:
    """Any num_sms in the table must satisfy DeepGEMM's descriptor contract."""
    cfg = _config_module()
    for name, (num_sms, _dims, _bn64) in cfg._O_PROJ_DECODE_SCHEDULES.items():
        if num_sms is not None:
            validate_num_sms(num_sms)


def test_schedule_defaults_to_the_accepted_candidate(monkeypatch) -> None:
    """Default must be a schedule that has actually cleared the plan gates."""
    cfg = _config_module()
    monkeypatch.delenv("SGLANG_GLM52_O_PROJ_DECODE_SCHED", raising=False)
    assert cfg.o_proj_decode_schedule_name() == cfg._O_PROJ_DECODE_SCHEDULE_DEFAULT


@pytest.mark.parametrize(
    "name,expected",
    [
        ("nk148", (None, "nk", False)),
        ("bn64", (None, "nk", True)),
        ("nk94", (94, "nk", False)),
    ],
)
def test_schedule_env_selects_each_arm(monkeypatch, name, expected) -> None:
    cfg = _config_module()
    monkeypatch.setenv("SGLANG_GLM52_O_PROJ_DECODE_SCHED", name)
    assert cfg.o_proj_decode_schedule_name() == name
    assert cfg.o_proj_decode_schedule() == expected


def test_unknown_schedule_fails_closed(monkeypatch) -> None:
    """A typo must raise, never silently time the wrong kernel."""
    cfg = _config_module()
    monkeypatch.setenv("SGLANG_GLM52_O_PROJ_DECODE_SCHED", "nk147")
    with pytest.raises(ValueError, match="SGLANG_GLM52_O_PROJ_DECODE_SCHED"):
        cfg.o_proj_decode_schedule_name()


def test_profiler_range_names_the_schedule(monkeypatch) -> None:
    """The infini_kernel profiler symbol must identify the schedule that ran."""
    pytest.importorskip("sglang")
    from sglang.srt.layers.glm52_opt import dispatch
    from sglang.srt.layers.glm52_opt.registry import _E2E_DECODE

    spec = _E2E_DECODE["o_proj"]
    monkeypatch.setenv("SGLANG_GLM52_O_PROJ_DECODE_SCHED", "bn64")
    name = dispatch._profiler_range_name(spec, 16)
    assert name.startswith("infini_kernel_glm52_attn_o_decode_nk_bn64")
    assert "N=6144" in name and "K=16384" in name

    monkeypatch.setenv("SGLANG_GLM52_O_PROJ_DECODE_SCHED", "nk148")
    assert "nk148" in dispatch._profiler_range_name(spec, 32)
