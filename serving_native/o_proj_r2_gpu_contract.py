"""GPU contract + performance gate for the round-2 decode o_proj schedule.

Round 1 accepted a graph-only ``compiled_dims="nk"`` candidate on DeepGEMM's
default launch-SM count.  Round 2 asks whether the *schedule* that default picks
is the right one, so the **denominator here is the frozen round-1 candidate**
(``nk148``), not stock.  Stock is timed too, but only as a reported reference --
it is never a candidate and never the acceptance floor.

Arms (all run in one process on one leased B200)
-----------------------------------------------
``stock``    production ``w8a8_block_fp8_matmul_deepgemm`` (glm52_opt off)
``nk148``    round-1 candidate: ``compiled_dims="nk"``, DeepGEMM's own num_sms
``bn64``     round-2 identity: same fixed N/K on the cluster-free 96-tile layout

Why bn64.  DeepGEMM's SM100 comparator ranks "doing multicast is better" above
tile count, so at the stock 148 SMs this shape compiles to
BLOCK_M=16/BLOCK_N=128 -- ceil(6144/128) = 48 tiles on a 148-SM B200, and at
M=32 a second BLOCK_M row that streams the whole 100.7 MB weight matrix again.
That 2-CTA cluster shares no weight bytes at all: the FP8 1D1D kernel hard-codes
``num_tma_multicast=1``, so it only enables the 2-SM UMMA.

The device layout screen (``o_proj_r2_layout_screen.py``) measured this shape at
a flat ~81 GB/s per occupied tile across 28..48 tiles at constant traffic, i.e.
it is per-SM-bandwidth-limited and tile count sets throughput.  No legal
``num_sms`` raises M=16 above 48 tiles (DeepGEMM asserts ``num_sms % 2 == 0``,
so a cluster can never be disqualified by parity), so ``bn64`` reaches
BLOCK_M=32/BLOCK_N=64 -- 96 single-wave tiles at both M buckets, one weight
sweep each -- through a narrow per-call descriptor bit in the task's DeepGEMM
build, loaded as an overlay so the installed package is untouched.

Lanes
-----
A. eager + graph-only on declines before any GEMM launch (per-arm);
B. eager + ``=0`` still selects the candidate exactly once;
C. the captured leaf is exactly one clean GEMM node, and every arm's kernel
   identity is distinct from stock *and* from the round-1 candidate;
L. the captured kernel's decoded template parameters equal the CPU layout
   model's prediction -- i.e. the device really ran the schedule we reasoned
   about (``o_proj_sm100_layout_model``);
E. correctness: every candidate is bit-identical to stock *and* to ``nk148``,
   eager, in-graph, and through the containing region;
F. graph LEAF speedup vs ``nk148`` (gated) and vs ``stock`` (reported);
G. graph CONTAINING-REGION (o_proj linear apply = dynamic FP8 quant + GEMM)
   speedup vs ``nk148`` (gated) and vs ``stock`` (reported).

The audit refuses a dataset spanning more than one GPU uuid: paired B200 ratios
on this host are not portable between devices.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import statistics
import sys
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from serving_native.moe_w2_graph_only_gpu_contract import (  # noqa: E402
    _time_alternating_series,
)
from serving_native.o_proj_sm100_layout_model import (  # noqa: E402
    decode_sm100_gemm_symbol,
    layout_matches_symbol,
    o_proj_layout,
)

N = 6144
K = 16384
M_VALUES = (16, 32)
BLOCK = [128, 128]
GRAPH_ONLY_ENV = "SGLANG_GLM52_O_PROJ_GRAPH_ONLY"
SCHED_ENV = "SGLANG_GLM52_O_PROJ_DECODE_SCHED"

STOCK = "stock"
BASELINE = "nk148"  # frozen round-1 candidate == the acceptance denominator
CANDIDATES = ("bn64",)  # the round-2 identity (plan allows <=2)
ARMS = (STOCK, BASELINE) + CANDIDATES

# num_sms each arm hands DeepGEMM (None = DeepGEMM's multiProcessorCount).
ARM_NUM_SMS: dict[str, int | None] = {STOCK: None, BASELINE: None, "bn64": None}
# Arms whose layout the stock SM100 comparator does NOT produce: their expected
# layout comes from the scoped descriptor bit, not from num_sms.
ARM_FORCED_LAYOUT: dict[str, tuple[int, int, int, int, bool]] = {
    # arm -> (block_m, block_n, num_stages, cluster_size, swap_ab)
    "bn64": (32, 64, 16, 1, False),
}

# Plan floor: every estimator, every series, on the required graph lanes.
GRAPH_WIN_FLOOR = 1.03

# Gated pairings (reference, candidate) and reported-only pairings.
GATED_PAIRS = tuple((BASELINE, c) for c in CANDIDATES)
REPORTED_PAIRS = ((STOCK, BASELINE),) + tuple((STOCK, c) for c in CANDIDATES)
ALL_PAIRS = GATED_PAIRS + REPORTED_PAIRS

EST_FIELDS = (
    "pooled_speedup",
    "order_balanced_speedup",
    "ab_median_speedup",
    "ba_median_speedup",
)


def _set_opt(enabled: bool) -> None:
    os.environ["SGLANG_GLM52_OPT"] = "1" if enabled else "0"


def _set_graph_only(enabled: bool) -> None:
    os.environ[GRAPH_ONLY_ENV] = "1" if enabled else "0"


def _select_arm(arm: str) -> None:
    """Point the process at one arm. ``stock`` turns glm52_opt off entirely."""
    if arm == STOCK:
        _set_opt(False)
        return
    _set_opt(True)
    os.environ[SCHED_ENV] = arm


def _gpu_uuid(torch) -> str:
    env = os.environ.get("GLM52_PHYSICAL_GPU_UUID", "").strip()
    if env:
        return env
    try:
        return str(torch.cuda.get_device_properties(0).uuid)
    except Exception:
        return "unknown"


def _build_inputs(torch, device, m: int) -> dict[str, Any]:
    """Frozen decode o_proj inputs on the packed-UE8M0 ABI (same as round 1)."""
    torch.manual_seed(0)
    x = torch.randn((m, K), device=device, dtype=torch.bfloat16)
    weight = torch.randn((N, K), device=device, dtype=torch.bfloat16).to(
        torch.float8_e4m3fn
    )
    weight_scale = torch.full(
        (K // 128 // 4, N), 0x7F7F7F7F, device=device, dtype=torch.int32
    ).T
    return {"x": x, "weight": weight, "weight_scale": weight_scale, "m": m}


def _quantize_act(torch, x):
    from sglang.kernels.ops.quantization.fp8_kernel import (
        sglang_per_token_group_quant_fp8,
    )
    from sglang.srt.layers import deep_gemm_wrapper

    return sglang_per_token_group_quant_fp8(
        x,
        BLOCK[1],
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0,
    )


def _stock_leaf(torch, q, weight, s, weight_scale):
    from sglang.kernels.ops.quantization.fp8_kernel import (
        w8a8_block_fp8_matmul_deepgemm,
    )

    return w8a8_block_fp8_matmul_deepgemm(
        q, weight, s, weight_scale, BLOCK, torch.bfloat16
    )


def _candidate_leaf(torch, q, weight, s, weight_scale):
    from sglang.srt.layers.glm52_opt.context import op_context
    from sglang.srt.layers.glm52_opt.dispatch import try_dispatch_fp8_gemm

    with op_context("o_proj"):
        return try_dispatch_fp8_gemm(q, weight, s, weight_scale, BLOCK, torch.bfloat16)


def _leaf_for_arm(torch, arm, q, weight, s, weight_scale):
    """Run one arm's leaf. ``stock`` never goes through the provider at all."""
    _select_arm(arm)
    if arm == STOCK:
        return _stock_leaf(torch, q, weight, s, weight_scale)
    return _candidate_leaf(torch, q, weight, s, weight_scale)


def _region(torch, x, weight, weight_scale):
    """Production o_proj linear apply: dynamic FP8 quant + dispatched GEMM."""
    from sglang.srt.layers.glm52_opt.context import op_context
    from sglang.srt.layers.quantization.fp8_utils import (
        deepgemm_w8a8_block_fp8_linear_with_fallback,
    )

    with op_context("o_proj"):
        return deepgemm_w8a8_block_fp8_linear_with_fallback(x, weight, BLOCK, weight_scale)


def _capture(torch, device, fn) -> dict[str, Any]:
    """Warm on a side stream then capture one graph; return graph + topology."""
    from serving_native.contract_v2 import inspect_cuda_graph

    stream = torch.cuda.Stream(device=device)
    current = torch.cuda.current_stream(device)
    stream.wait_stream(current)
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    stream.synchronize()
    current.wait_stream(stream)

    graph = torch.cuda.CUDAGraph(keep_graph=True)
    out_holder: list[Any] = []
    with torch.cuda.stream(stream):
        with torch.cuda.graph(graph, stream=stream):
            out_holder.append(fn())
    stream.synchronize()
    current.wait_stream(stream)
    inspected = inspect_cuda_graph(int(graph.raw_cuda_graph()))
    inspected["graph"] = graph
    inspected["out"] = out_holder[0]
    return inspected


def _gemm_identities(inspected: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "kernel": node.get("kernel"),
            "grid": node.get("grid"),
            "block": node.get("block"),
            "shared_memory_bytes": node.get("shared_memory_bytes"),
        }
        for node in inspected["nodes"]
        if "KERNEL" in str(node.get("type", ""))
    ]


def _median_us(series: list[dict[str, Any]], implementation: str) -> float:
    """Median across series of one arm's p50 latency, in microseconds."""
    field = f"{implementation}_p50_ms"
    vals = [s["performance_estimates"][field] * 1000.0 for s in series]
    return round(statistics.median(vals), 3) if vals else float("nan")


def _run_m(torch, device, m: int, args) -> dict[str, Any]:
    ev: dict[str, Any] = {"m": m, "n": N, "k": K}
    inp = _build_inputs(torch, device, m)
    x, weight, weight_scale = inp["x"], inp["weight"], inp["weight_scale"]

    os.environ["SGLANG_GLM52_OPT_PROFILE"] = "e2e_candidates"
    os.environ["SGLANG_GLM52_OPT_OPS"] = "o_proj"
    from sglang.srt.layers.glm52_opt.context import set_forward_mode
    from sglang.srt.layers.glm52_opt.dispatch import _HIT_COUNTS
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    set_forward_mode(ForwardMode.DECODE, m)
    hit_key = f"fp8_gemm/fixed_nk:o_proj:decode:m{m}"

    q, s = _quantize_act(torch, x)
    ev["x_scale_dtype"] = str(s.dtype)
    ev["x_scale_shape"] = list(s.shape)
    ev["x_scale_stride"] = list(s.stride())

    # Stock reference output — the bit-exactness oracle for every arm.
    _select_arm(STOCK)
    stock_leaf_out = _stock_leaf(torch, q, weight, s, weight_scale).clone()

    # --- A/B dispatch contract, per candidate arm --------------------------
    ev["A_eager_graph_only_declines"] = {}
    ev["B_eager_diagnostic_selects"] = {}
    ev["E_eager_max_abs_err_vs_stock"] = {}
    eager_outs: dict[str, Any] = {}
    for arm in (BASELINE,) + CANDIDATES:
        _select_arm(arm)
        _set_graph_only(True)
        before = _HIT_COUNTS.get(hit_key, 0)
        decline = _candidate_leaf(torch, q, weight, s, weight_scale)
        torch.cuda.synchronize()
        ev["A_eager_graph_only_declines"][arm] = {
            "returned_none": decline is None,
            "hit_delta": _HIT_COUNTS.get(hit_key, 0) - before,
        }

        _set_graph_only(False)
        before = _HIT_COUNTS.get(hit_key, 0)
        diag = _candidate_leaf(torch, q, weight, s, weight_scale)
        torch.cuda.synchronize()
        ev["B_eager_diagnostic_selects"][arm] = {
            "returned_tensor": isinstance(diag, torch.Tensor),
            "hit_delta": _HIT_COUNTS.get(hit_key, 0) - before,
        }
        ev["E_eager_max_abs_err_vs_stock"][arm] = (
            float((diag - stock_leaf_out).abs().max().item())
            if isinstance(diag, torch.Tensor)
            else None
        )
        eager_outs[arm] = diag.clone() if isinstance(diag, torch.Tensor) else None

    # Bit-exactness between arms (a candidate must equal the r1 candidate too).
    ev["E_eager_max_abs_err_vs_baseline"] = {
        arm: (
            float((eager_outs[arm] - eager_outs[BASELINE]).abs().max().item())
            if eager_outs.get(arm) is not None and eager_outs.get(BASELINE) is not None
            else None
        )
        for arm in CANDIDATES
    }
    del eager_outs

    # --- JIT-compile every arm's kernel BEFORE any capture ------------------
    # DeepGEMM JIT compilation inside a CUDA-graph capture is illegal and would
    # abort the lease, so warm each arm eagerly (graph-only off) first.
    _set_graph_only(False)
    for arm in ARMS:
        for _ in range(3):
            _leaf_for_arm(torch, arm, q, weight, s, weight_scale)
            _region(torch, x, weight, weight_scale)
    torch.cuda.synchronize()

    # --- C/L. capture each arm's leaf; verify identity and layout ----------
    _set_graph_only(True)
    leaf_caps: dict[str, dict[str, Any]] = {}
    for arm in ARMS:
        _select_arm(arm)
        leaf_caps[arm] = _capture(
            torch, device, lambda a=arm: _leaf_for_arm(torch, a, q, weight, s, weight_scale)
        )

    ev["C_leaf_graph"] = {}
    ev["L_layout"] = {}
    for arm in ARMS:
        ids = _gemm_identities(leaf_caps[arm])
        ev["C_leaf_graph"][arm] = {
            "node_count": leaf_caps[arm]["node_count"],
            "kernel_node_count": len(ids),
            "gemm_identities": ids,
            "forbidden_nodes": leaf_caps[arm]["forbidden_nodes"],
        }
        # L. decode the template parameters the device actually ran and compare
        # against the CPU layout model's prediction for this arm's num_sms.
        entry: dict[str, Any] = {"num_sms_override": ARM_NUM_SMS[arm]}
        try:
            decoded = decode_sm100_gemm_symbol(ids[0]["kernel"])
            entry["decoded"] = decoded
            if arm in ARM_FORCED_LAYOUT:
                bm, bn, stages, cluster, swap_ab = ARM_FORCED_LAYOUT[arm]
                entry["predicted"] = (
                    f"bm={bm} bn={bn} stages={stages} cluster={cluster} "
                    f"swap_ab={int(swap_ab)} (forced by descriptor bit)"
                )
                want = {
                    "block_m": bm, "block_n": bn, "num_stages": stages,
                    "cluster_size": cluster, "swap_ab": swap_ab,
                }
                entry["mismatches"] = [
                    f"{f}: expected {v!r} != device {decoded.get(f)!r}"
                    for f, v in want.items()
                    if decoded.get(f) != v
                ]
            else:
                predicted_sms = ARM_NUM_SMS[arm] or decoded.get("num_sms")
                predicted = o_proj_layout(m, int(predicted_sms))
                entry["predicted"] = predicted.describe()
                entry["mismatches"] = layout_matches_symbol(predicted, decoded)
            entry["weight_sweeps"] = -(-m // decoded["block_m"])
            entry["active_tiles"] = (-(-m // decoded["block_m"])) * (
                -(-N // decoded["block_n"])
            )
        except Exception as exc:  # decoder/model failure must be visible, not fatal
            entry["error"] = f"{type(exc).__name__}: {exc}"
            entry["mismatches"] = [entry["error"]]
        ev["L_layout"][arm] = entry

    # Every arm must be a genuinely distinct kernel from stock and from nk148.
    ev["C_distinct_from_stock"] = {
        arm: _gemm_identities(leaf_caps[arm]) != _gemm_identities(leaf_caps[STOCK])
        for arm in (BASELINE,) + CANDIDATES
    }
    ev["C_distinct_from_baseline"] = {
        arm: _gemm_identities(leaf_caps[arm]) != _gemm_identities(leaf_caps[BASELINE])
        for arm in CANDIDATES
    }

    # --- E. in-graph correctness -------------------------------------------
    for cap in leaf_caps.values():
        cap["graph"].replay()
    torch.cuda.synchronize()
    ev["E_graph_max_abs_err_vs_stock"] = {
        arm: float((leaf_caps[arm]["out"] - stock_leaf_out).abs().max().item())
        for arm in ARMS
    }
    ev["E_graph_max_abs_err_vs_baseline"] = {
        arm: float(
            (leaf_caps[arm]["out"] - leaf_caps[BASELINE]["out"]).abs().max().item()
        )
        for arm in CANDIDATES
    }

    # --- G capture: containing region per arm ------------------------------
    region_caps: dict[str, dict[str, Any]] = {}
    for arm in ARMS:
        _select_arm(arm)
        region_caps[arm] = _capture(
            torch, device, lambda: _region(torch, x, weight, weight_scale)
        )
    for cap in region_caps.values():
        cap["graph"].replay()
    torch.cuda.synchronize()
    ev["G_region_node_types"] = {
        arm: region_caps[arm]["node_type_counts"] for arm in ARMS
    }
    ev["G_region_max_abs_err_vs_stock"] = {
        arm: float((region_caps[arm]["out"] - region_caps[STOCK]["out"]).abs().max().item())
        for arm in ARMS
    }
    ev["G_region_max_abs_err_vs_baseline"] = {
        arm: float(
            (region_caps[arm]["out"] - region_caps[BASELINE]["out"]).abs().max().item()
        )
        for arm in CANDIDATES
    }

    # --- F/G. paired timing, three independent alternating series ----------
    def pair_series(caps: dict[str, dict[str, Any]], ref: str, cand: str):
        return [
            _time_alternating_series(
                torch,
                caps[ref]["graph"].replay,
                caps[cand]["graph"].replay,
                series_index=i,
                warmup=args.warmup,
                pairs=args.pairs,
            )
            for i in range(args.series)
        ]

    ev["F_graph_leaf_series"] = {}
    ev["G_graph_region_series"] = {}
    for ref, cand in ALL_PAIRS:
        key = f"{cand}_vs_{ref}"
        ev["F_graph_leaf_series"][key] = pair_series(leaf_caps, ref, cand)
        ev["G_graph_region_series"][key] = pair_series(region_caps, ref, cand)

    # Absolute medians (roofline context; device-specific, ratios are the gate).
    ev["absolute_us"] = {
        "leaf": {
            STOCK: _median_us(
                ev["F_graph_leaf_series"][f"{BASELINE}_vs_{STOCK}"], "reference"
            ),
            BASELINE: _median_us(
                ev["F_graph_leaf_series"][f"{CANDIDATES[0]}_vs_{BASELINE}"], "reference"
            ),
            **{
                c: _median_us(
                    ev["F_graph_leaf_series"][f"{c}_vs_{BASELINE}"], "candidate"
                )
                for c in CANDIDATES
            },
        },
        "region": {
            STOCK: _median_us(
                ev["G_graph_region_series"][f"{BASELINE}_vs_{STOCK}"], "reference"
            ),
            BASELINE: _median_us(
                ev["G_graph_region_series"][f"{CANDIDATES[0]}_vs_{BASELINE}"],
                "reference",
            ),
            **{
                c: _median_us(
                    ev["G_graph_region_series"][f"{c}_vs_{BASELINE}"], "candidate"
                )
                for c in CANDIDATES
            },
        },
    }

    set_forward_mode(None)
    for cap in (*leaf_caps.values(), *region_caps.values()):
        cap.pop("graph", None)
        cap.pop("out", None)
    del q, s, weight, weight_scale, x, stock_leaf_out, leaf_caps, region_caps
    gc.collect()
    torch.cuda.empty_cache()
    return ev


def run(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("o_proj r2 contract requires a CUDA device")
    device = torch.device("cuda:0")

    # The server-wide JIT pre-compile enumeration (thousands of M) would burn
    # the lease and the disk budget; this contract compiles only what it times.
    os.environ.setdefault("SGLANG_JIT_DEEPGEMM_PRECOMPILE", "0")
    from sglang.srt.layers.deep_gemm_wrapper import compile_utils

    compile_utils._ENABLE_JIT_DEEPGEMM_PRECOMPILE = False

    import deep_gemm

    evidence: dict[str, Any] = {
        "contract": "glm52-o-proj-decode-r2-schedule-gpu-v1",
        "op": "o_proj",
        "phase": "decode",
        "n": N,
        "k": K,
        "m_values": list(M_VALUES),
        "arms": list(ARMS),
        "baseline_arm": BASELINE,
        "candidate_arms": list(CANDIDATES),
        "gated_pairs": [f"{c}_vs_{r}" for r, c in GATED_PAIRS],
        "reported_pairs": [f"{c}_vs_{r}" for r, c in REPORTED_PAIRS],
        "arm_num_sms": ARM_NUM_SMS,
        "graph_win_floor": GRAPH_WIN_FLOOR,
        "gpu_uuid": _gpu_uuid(torch),
        "physical_gpu": os.environ.get("GLM52_PHYSICAL_GPU", ""),
        "torch_version": torch.__version__,
        "deepgemm_default_num_sms": int(deep_gemm.get_num_sms()),
        "device_sm_count": int(torch.cuda.get_device_properties(0).multi_processor_count),
    }
    from sglang.srt.layers import deep_gemm_wrapper

    evidence["deepgemm_scale_ue8m0"] = bool(
        getattr(deep_gemm_wrapper, "DEEPGEMM_SCALE_UE8M0", False)
    )
    evidence["by_m"] = {str(m): _run_m(torch, device, m, args) for m in M_VALUES}
    # DeepGEMM's global num_sms must be exactly where we found it.
    evidence["deepgemm_num_sms_after"] = int(deep_gemm.get_num_sms())
    return evidence


def audit(evidence: dict[str, Any]) -> list[str]:
    """Plan-required gates. The acceptance denominator is the round-1 candidate."""
    failures: list[str] = []
    if evidence.get("gpu_uuid", "unknown") in ("", "unknown"):
        failures.append("gpu: no resolvable GPU uuid recorded")
    if not evidence.get("deepgemm_scale_ue8m0"):
        failures.append("abi: DEEPGEMM_SCALE_UE8M0 is False — not the packed-UE8M0 path")
    if evidence.get("deepgemm_num_sms_after") != evidence.get("deepgemm_default_num_sms"):
        failures.append(
            "leak: deep_gemm num_sms was not restored "
            f"({evidence.get('deepgemm_default_num_sms')} -> "
            f"{evidence.get('deepgemm_num_sms_after')})"
        )

    for m_key, ev in evidence["by_m"].items():
        tag = f"M{m_key}"
        if ev.get("x_scale_dtype") != "torch.int32":
            failures.append(f"{tag} abi: x_scale dtype {ev.get('x_scale_dtype')} != int32")

        for arm in (BASELINE,) + CANDIDATES:
            a = ev["A_eager_graph_only_declines"][arm]
            if not a["returned_none"] or a["hit_delta"] != 0:
                failures.append(f"{tag} A[{arm}]: eager graph-only did not decline")
            b = ev["B_eager_diagnostic_selects"][arm]
            if not b["returned_tensor"] or b["hit_delta"] != 1:
                failures.append(f"{tag} B[{arm}]: diagnostic eager did not select once")

        for arm in ARMS:
            c = ev["C_leaf_graph"][arm]
            if c["kernel_node_count"] != 1 or c["forbidden_nodes"]:
                failures.append(f"{tag} C[{arm}]: leaf graph is not one clean GEMM node")
            lay = ev["L_layout"][arm]
            if lay.get("mismatches"):
                failures.append(
                    f"{tag} L[{arm}]: device layout != CPU model prediction: "
                    + "; ".join(lay["mismatches"])
                )
        for arm in (BASELINE,) + CANDIDATES:
            if not ev["C_distinct_from_stock"].get(arm):
                failures.append(f"{tag} C[{arm}]: kernel identity equals stock (relabeled)")
        for arm in CANDIDATES:
            if not ev["C_distinct_from_baseline"].get(arm):
                failures.append(
                    f"{tag} C[{arm}]: kernel identity equals the round-1 candidate "
                    "(no new identity)"
                )

        # E. bit-exact against stock AND against the round-1 candidate.
        for label, table in (
            ("eager vs stock", ev["E_eager_max_abs_err_vs_stock"]),
            ("eager vs nk148", ev["E_eager_max_abs_err_vs_baseline"]),
            ("graph vs stock", ev["E_graph_max_abs_err_vs_stock"]),
            ("graph vs nk148", ev["E_graph_max_abs_err_vs_baseline"]),
            ("region vs stock", ev["G_region_max_abs_err_vs_stock"]),
            ("region vs nk148", ev["G_region_max_abs_err_vs_baseline"]),
        ):
            for arm, err in table.items():
                if err not in (0.0, 0):
                    failures.append(f"{tag} E[{arm}] {label}: max_abs_err={err}")

    return failures


def gate_table(evidence: dict[str, Any]) -> dict[str, Any]:
    """Per-candidate verdict: does it clear GRAPH_WIN_FLOOR vs nk148 everywhere?"""
    def worst(series_list: list[dict[str, Any]]) -> float:
        """Worst estimator across all series. Non-finite is worst of all.

        ``min()`` would silently step over a NaN (``nan < x`` is False), so a
        degenerate estimator must be mapped to -inf rather than skipped.
        """
        values = [
            s["performance_estimates"][f] for s in series_list for f in EST_FIELDS
        ]
        return min((v if math.isfinite(v) else -math.inf) for v in values)

    table: dict[str, Any] = {}
    for cand in CANDIDATES:
        key = f"{cand}_vs_{BASELINE}"
        worst_leaf, worst_region = math.inf, math.inf
        detail: dict[str, Any] = {}
        for m_key, ev in evidence["by_m"].items():
            lw = worst(ev["F_graph_leaf_series"][key])
            rw = worst(ev["G_graph_region_series"][key])
            detail[f"M{m_key}"] = {
                "graph_leaf_worst": round(lw, 4),
                "graph_region_worst": round(rw, 4),
            }
            worst_leaf, worst_region = min(worst_leaf, lw), min(worst_region, rw)
        table[cand] = {
            "vs": BASELINE,
            "by_m": detail,
            "worst_graph_leaf": round(worst_leaf, 4),
            "worst_graph_region": round(worst_region, 4),
            "clears_floor": worst_leaf >= GRAPH_WIN_FLOOR
            and worst_region >= GRAPH_WIN_FLOOR,
        }
    return table


def reported_vs_stock(evidence: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for arm in (BASELINE,) + CANDIDATES:
        key = f"{arm}_vs_{STOCK}"
        out[arm] = {}
        for m_key, ev in evidence["by_m"].items():
            def med(series):
                vals = [
                    s["performance_estimates"]["order_balanced_speedup"] for s in series
                ]
                return round(sorted(vals)[len(vals) // 2], 4)

            out[arm][f"M{m_key}"] = {
                "graph_leaf": med(ev["F_graph_leaf_series"][key]),
                "graph_region": med(ev["G_graph_region_series"][key]),
            }
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", type=int, default=3)
    parser.add_argument("--pairs", type=int, default=40)
    parser.add_argument("--warmup", type=int, default=6)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    evidence = run(args)
    failures = audit(evidence)
    evidence["failures"] = failures
    evidence["gate_table"] = gate_table(evidence)
    evidence["reported_vs_stock"] = reported_vs_stock(evidence)
    evidence["absolute_us"] = {
        f"M{m}": evidence["by_m"][str(m)]["absolute_us"] for m in M_VALUES
    }
    accepted = [c for c, g in evidence["gate_table"].items() if g["clears_floor"]]
    evidence["accepted_candidates"] = accepted
    evidence["status"] = "pass" if (not failures and accepted) else "fail"
    evidence["layout_summary"] = {
        f"M{m}": {
            arm: evidence["by_m"][str(m)]["L_layout"][arm].get("predicted")
            for arm in ARMS
        }
        for m in M_VALUES
    }

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "status": evidence["status"],
                "gpu_uuid": evidence["gpu_uuid"],
                "layout_summary": evidence["layout_summary"],
                "gate_table": evidence["gate_table"],
                "reported_vs_stock": evidence["reported_vs_stock"],
                "absolute_us": evidence["absolute_us"],
                "failures": failures,
            },
            indent=2,
        )
    )
    return 0 if evidence["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
