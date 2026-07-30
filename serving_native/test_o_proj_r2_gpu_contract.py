"""CPU contracts for the round-2 decode o_proj GPU contract's audit logic.

The GPU contract decides an acceptance, so its ``audit``/``gate_table`` must be
exercised on CPU with synthetic evidence *before* a lease is spent -- a gate that
silently passes is worse than no gate.  These tests pin, in particular, that:

- the acceptance denominator is the frozen round-1 candidate, not stock;
- a candidate whose kernel identity equals stock or equals the round-1 candidate
  is rejected (no "stock relabeled", no "no new identity");
- any non-zero numeric difference fails, in every direction that is checked;
- a device layout that disagrees with the CPU model fails;
- a single sub-floor estimator in a single series on a single M denies the gate.

Run CPU-only:

    CUDA_VISIBLE_DEVICES="" pytest -q serving_native/test_o_proj_r2_gpu_contract.py
"""

from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from serving_native import o_proj_r2_gpu_contract as c  # noqa: E402
from serving_native.o_proj_sm100_layout_model import o_proj_layout  # noqa: E402


def _series(ratio: float, ref_ms: float = 0.030) -> dict:
    est = {
        "pair_count": 40,
        "pooled_speedup": ratio,
        "order_balanced_speedup": ratio,
        "ab_median_speedup": ratio,
        "ba_median_speedup": ratio,
        "reference_p50_ms": ref_ms,
        "candidate_p50_ms": ref_ms / ratio,
    }
    return {"series_index": 0, "performance_estimates": est}


def _fake_symbol(*, block_m: int, block_n: int, stages: int, cluster: int,
                 swap_ab: bool, num_sms: int, shape_n: int, shape_k: int,
                 shape_m: int = 0) -> str:
    """Build a mangled symbol matching the decoder's field order."""
    uints = [128, 128, 128, shape_m, shape_n, shape_k, block_m, block_n, 128, 1,
             128, 128, 128, stages, 128, 128, cluster, num_sms]
    body = "".join(f"Lj{v}E" for v in uints[:16])
    body += f"Lj{cluster}E" + "Lb1E" + f"Lj{num_sms}E"
    body += f"Lb{int(swap_ab)}E" + "Lb1E" + "Lb0E"
    return "_ZN9deep_gemm28sm100_fp8_fp4_gemm_1d1d_implI" + body + "EEv"


def _arm_symbol(m: int, arm: str) -> str:
    num_sms = c.ARM_NUM_SMS[arm] or 148
    if arm in c.ARM_FORCED_LAYOUT:
        bm, bn, stages, cluster, swap_ab = c.ARM_FORCED_LAYOUT[arm]
    else:
        sel = o_proj_layout(m, num_sms)
        bm, bn = sel.layout.block_m, sel.layout.block_n
        stages, cluster, swap_ab = (
            sel.num_stages, sel.layout.cluster_size, sel.layout.swap_ab,
        )
    return _fake_symbol(
        block_m=bm, block_n=bn, stages=stages, cluster=cluster, swap_ab=swap_ab,
        num_sms=num_sms,
        shape_n=0 if arm == c.STOCK else c.N,
        shape_k=0 if arm == c.STOCK else c.K,
    )


def _evidence(*, leaf_ratio: float = 1.40, region_ratio: float = 1.30) -> dict:
    by_m = {}
    for m in c.M_VALUES:
        ev = {
            "m": m,
            "n": c.N,
            "k": c.K,
            "x_scale_dtype": "torch.int32",
            "A_eager_graph_only_declines": {
                a: {"returned_none": True, "hit_delta": 0}
                for a in (c.BASELINE,) + c.CANDIDATES
            },
            "B_eager_diagnostic_selects": {
                a: {"returned_tensor": True, "hit_delta": 1}
                for a in (c.BASELINE,) + c.CANDIDATES
            },
            "E_eager_max_abs_err_vs_stock": {a: 0.0 for a in (c.BASELINE,) + c.CANDIDATES},
            "E_eager_max_abs_err_vs_baseline": {a: 0.0 for a in c.CANDIDATES},
            "E_graph_max_abs_err_vs_stock": {a: 0.0 for a in c.ARMS},
            "E_graph_max_abs_err_vs_baseline": {a: 0.0 for a in c.CANDIDATES},
            "G_region_max_abs_err_vs_stock": {a: 0.0 for a in c.ARMS},
            "G_region_max_abs_err_vs_baseline": {a: 0.0 for a in c.CANDIDATES},
            "C_leaf_graph": {
                a: {
                    "node_count": 1,
                    "kernel_node_count": 1,
                    "gemm_identities": [{"kernel": _arm_symbol(m, a)}],
                    "forbidden_nodes": [],
                }
                for a in c.ARMS
            },
            "C_distinct_from_stock": {a: True for a in (c.BASELINE,) + c.CANDIDATES},
            "C_distinct_from_baseline": {a: True for a in c.CANDIDATES},
            "L_layout": {},
            "F_graph_leaf_series": {},
            "G_graph_region_series": {},
            "absolute_us": {"leaf": {}, "region": {}},
        }
        for a in c.ARMS:
            ev["L_layout"][a] = {
                "num_sms_override": c.ARM_NUM_SMS[a],
                "predicted": "modelled",
                "mismatches": [],
            }
        for ref, cand in c.ALL_PAIRS:
            key = f"{cand}_vs_{ref}"
            lr = leaf_ratio if ref == c.BASELINE else leaf_ratio * 1.4
            rr = region_ratio if ref == c.BASELINE else region_ratio * 1.3
            ev["F_graph_leaf_series"][key] = [_series(lr) for _ in range(3)]
            ev["G_graph_region_series"][key] = [_series(rr) for _ in range(3)]
        by_m[str(m)] = ev
    return {
        "gpu_uuid": "GPU-test",
        "deepgemm_scale_ue8m0": True,
        "deepgemm_default_num_sms": 148,
        "deepgemm_num_sms_after": 148,
        "by_m": by_m,
    }


# --- happy path -------------------------------------------------------------


def test_clean_evidence_passes_and_accepts_the_identity() -> None:
    ev = _evidence()
    assert c.audit(ev) == []
    table = c.gate_table(ev)
    assert set(table) == set(c.CANDIDATES)
    assert all(v["clears_floor"] for v in table.values())
    assert all(v["vs"] == c.BASELINE for v in table.values())


def test_denominator_is_the_round1_candidate_not_stock() -> None:
    """A candidate that beats stock but not nk148 must NOT clear the gate."""
    ev = _evidence(leaf_ratio=1.00, region_ratio=1.00)  # vs nk148: no gain
    assert c.audit(ev) == []  # correctness/identity are fine...
    table = c.gate_table(ev)
    assert not any(v["clears_floor"] for v in table.values())  # ...but no acceptance
    # and the reported-vs-stock numbers are still large, proving the gate does
    # not read them.
    vs_stock = c.reported_vs_stock(ev)
    assert vs_stock[c.CANDIDATES[0]]["M16"]["graph_leaf"] > 1.03


# --- identity / relabeling --------------------------------------------------


@pytest.mark.parametrize("arm", list(c.CANDIDATES))
def test_identity_equal_to_stock_fails(arm: str) -> None:
    ev = _evidence()
    ev["by_m"]["16"]["C_distinct_from_stock"][arm] = False
    assert any("equals stock" in f for f in c.audit(ev))


@pytest.mark.parametrize("arm", list(c.CANDIDATES))
def test_identity_equal_to_round1_candidate_fails(arm: str) -> None:
    """A new num_sms that happens to compile the same kernel is not an identity."""
    ev = _evidence()
    ev["by_m"]["32"]["C_distinct_from_baseline"][arm] = False
    assert any("no new identity" in f for f in c.audit(ev))


def test_multiple_kernel_nodes_fail() -> None:
    ev = _evidence()
    ev["by_m"]["16"]["C_leaf_graph"][c.CANDIDATES[0]]["kernel_node_count"] = 2
    assert any("not one clean GEMM node" in f for f in c.audit(ev))


def test_forbidden_nodes_fail() -> None:
    ev = _evidence()
    ev["by_m"]["16"]["C_leaf_graph"][c.CANDIDATES[0]]["forbidden_nodes"] = ["MEMCPY"]
    assert any("not one clean GEMM node" in f for f in c.audit(ev))


# --- layout verification ----------------------------------------------------


def test_device_layout_disagreeing_with_model_fails() -> None:
    ev = _evidence()
    ev["by_m"]["16"]["L_layout"][c.CANDIDATES[0]]["mismatches"] = ["block_n: expected 64 != device 128"]
    failures = c.audit(ev)
    assert any("device layout != CPU model prediction" in f for f in failures)


def test_layout_decode_error_is_a_failure_not_a_pass() -> None:
    ev = _evidence()
    ev["by_m"]["32"]["L_layout"][c.CANDIDATES[0]] = {
        "num_sms_override": None,
        "error": "ValueError: not an SM100 fp8 1d1d GEMM symbol",
        "mismatches": ["ValueError: not an SM100 fp8 1d1d GEMM symbol"],
    }
    assert any(f"L[{c.CANDIDATES[0]}]" in f for f in c.audit(ev))


# --- correctness ------------------------------------------------------------


@pytest.mark.parametrize(
    "table_key,arm",
    [
        ("E_eager_max_abs_err_vs_stock", c.CANDIDATES[0]),
        ("E_eager_max_abs_err_vs_baseline", c.CANDIDATES[0]),
        ("E_graph_max_abs_err_vs_stock", c.CANDIDATES[0]),
        ("E_graph_max_abs_err_vs_baseline", c.CANDIDATES[0]),
        ("G_region_max_abs_err_vs_stock", c.CANDIDATES[0]),
        ("G_region_max_abs_err_vs_baseline", c.CANDIDATES[0]),
    ],
)
def test_any_numeric_difference_fails(table_key: str, arm: str) -> None:
    ev = _evidence()
    ev["by_m"]["16"][table_key][arm] = 0.03125
    failures = c.audit(ev)
    assert any(f"E[{arm}]" in f for f in failures), failures


# --- dispatch contract ------------------------------------------------------


def test_eager_not_declining_fails() -> None:
    ev = _evidence()
    ev["by_m"]["16"]["A_eager_graph_only_declines"][c.CANDIDATES[0]] = {
        "returned_none": False,
        "hit_delta": 1,
    }
    assert any("did not decline" in f for f in c.audit(ev))


def test_diagnostic_eager_not_selecting_fails() -> None:
    ev = _evidence()
    ev["by_m"]["32"]["B_eager_diagnostic_selects"][c.CANDIDATES[0]] = {
        "returned_tensor": True,
        "hit_delta": 0,
    }
    assert any("did not select once" in f for f in c.audit(ev))


# --- environment / hygiene --------------------------------------------------


def test_num_sms_leak_fails() -> None:
    """A candidate that leaves DeepGEMM's global num_sms changed poisons the run."""
    ev = _evidence()
    ev["deepgemm_num_sms_after"] = 147
    assert any("num_sms was not restored" in f for f in c.audit(ev))


def test_missing_gpu_uuid_fails() -> None:
    ev = _evidence()
    ev["gpu_uuid"] = "unknown"
    assert any("GPU uuid" in f for f in c.audit(ev))


def test_non_ue8m0_abi_fails() -> None:
    ev = _evidence()
    ev["deepgemm_scale_ue8m0"] = False
    assert any("DEEPGEMM_SCALE_UE8M0" in f for f in c.audit(ev))


# --- floor semantics --------------------------------------------------------


@pytest.mark.parametrize("m_key", ["16", "32"])
@pytest.mark.parametrize("lane", ["F_graph_leaf_series", "G_graph_region_series"])
@pytest.mark.parametrize("field", list(c.EST_FIELDS))
def test_one_subfloor_estimator_denies_the_gate(m_key: str, lane: str, field: str) -> None:
    """A single estimator, series, lane and M below 1.03 must deny acceptance."""
    ev = _evidence()
    key = f"{c.CANDIDATES[0]}_vs_{c.BASELINE}"
    ev["by_m"][m_key][lane][key][1]["performance_estimates"][field] = 1.0299
    table = c.gate_table(ev)
    assert not table[c.CANDIDATES[0]]["clears_floor"]
    # ...and the worst estimator is what gets reported, not an average.
    worst = min(
        table[c.CANDIDATES[0]]["worst_graph_leaf"],
        table[c.CANDIDATES[0]]["worst_graph_region"],
    )
    assert worst == pytest.approx(1.0299)


def test_exactly_at_the_floor_clears() -> None:
    ev = _evidence(leaf_ratio=1.03, region_ratio=1.03)
    assert all(v["clears_floor"] for v in c.gate_table(ev).values())


def test_non_finite_estimator_denies_the_gate() -> None:
    ev = _evidence()
    key = f"{c.CANDIDATES[0]}_vs_{c.BASELINE}"
    ev["by_m"]["16"]["F_graph_leaf_series"][key][0]["performance_estimates"][
        "pooled_speedup"
    ] = float("nan")
    assert not c.gate_table(ev)[c.CANDIDATES[0]]["clears_floor"]


# --- declared scope ---------------------------------------------------------


def test_at_most_two_round2_identities() -> None:
    """The plan allows <=2 new identities beyond the frozen round-1 candidate."""
    assert len(c.CANDIDATES) <= 2
    assert c.BASELINE not in c.CANDIDATES
    assert c.STOCK not in c.CANDIDATES


def test_every_arm_num_sms_is_within_the_device() -> None:
    """DeepGEMM host-asserts num_sms <= multiProcessorCount (148 on a B200)."""
    for arm, num_sms in c.ARM_NUM_SMS.items():
        assert num_sms is None or (1 <= num_sms <= 148 and num_sms % 2 == 0), arm
