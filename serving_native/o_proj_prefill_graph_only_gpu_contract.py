"""GPU contract + performance gate for the graph-only PREFILL o_proj dispatch.

Runs on one leased B200 and proves the prefill ``o_proj`` fixed-N/K graph-only
dispatch behaves, then times it against **production stock DeepGEMM** on the
locked packed-UE8M0 ABI at the promotional prefill buckets M ∈ {2048, 4096}.
It reuses the decode contract's leaf/region/capture/estimator helpers so the two
phases are measured identically; only the forward mode (EXTEND) and the locked M
set differ.

Unlike decode (memory-latency-bound, nk wins ~1.39×), prefill at these Ms is
compute/tensor-pipe bound (goal-13 NCU: 91% tensor-pipe, nk 256.86→256.13 µs),
so the ``compiled_dims="nk"`` specialization is expected to be **device-neutral**.
This contract therefore separates two independent things:

  * INTEGRITY gates (must pass for the measurement to be valid): a resolvable GPU
    uuid, the packed-UE8M0 production ABI, the dispatch contract A–D, bit-exact
    correctness, and decode non-regression on the same GPU.
  * The WIN gate (the disposition criterion, not a validity check): graph LEAF
    and graph CONTAINING-REGION ≥ 1.03 on all three series at both locked Ms.

A valid measurement whose win gate is not met is an honest ``no-replacement`` —
not a broken run. Disposition ∈ {external-acceptance-candidate, no-replacement,
invalid}. The whole comparison set (incl. the decode reconfirm) runs in one
process on one GPU; the audit refuses a dataset spanning more than one GPU uuid.

Lanes (per locked prefill M)
----------------------------
A. eager + graph-only=1 (production) declines before any GEMM launch (None);
B. eager + graph-only=0 (diagnostic) selects the fixed-N/K candidate;
C. capture selects the candidate; the captured leaf is exactly one GEMM node
   whose identity differs from stock;
D. the captured leaf is identical with graph-only on and off;
E. correctness: candidate == stock bit-for-bit, eager (diagnostic) and graph;
F. graph LEAF perf: candidate GEMM graph vs stock GEMM graph, three series;
G. graph CONTAINING-REGION perf: prefill o_proj linear apply (quant + GEMM),
   candidate graph vs stock graph, three series.
Plus: decode M16 non-regression (candidate still bit-exact and still ≥1.03 vs
stock on this GPU), and a leaf-only crossover diagnostic at M ∈ {256,512,1024}
that shows nk's win→neutral transition sits below the promotional prefill range.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

# Reuse the CPU-tested estimator and the decode contract's phase-agnostic leaf /
# region / capture helpers so prefill is measured exactly like decode.
from serving_native.moe_w2_graph_only_gpu_contract import (  # noqa: E402
    _time_alternating_series,
)
from serving_native.o_proj_graph_only_gpu_contract import (  # noqa: E402
    BLOCK,
    K,
    N,
    _build_inputs,
    _candidate_leaf,
    _capture,
    _gemm_identities,
    _gpu_uuid,
    _quantize_act,
    _region,
    _set_graph_only,
    _set_opt,
    _stock_leaf,
)

GRAPH_ONLY_ENV = "SGLANG_GLM52_O_PROJ_GRAPH_ONLY"
CANDIDATE_NVTX_SYMBOL = "infini_kernel_glm52_attn_o_prefill_nk"
# Locked promotional prefill buckets (chunked-prefill dominant M). Gate Ms.
M_VALUES = (2048, 4096)
# Diagnostic-only: shows where nk transitions from win (memory-bound, M≲256) to
# neutral (compute-bound). Never gates the disposition.
CROSSOVER_MS = (256, 512, 1024)
# Decode reconfirm bucket (decode non-regression on the same GPU).
DECODE_NONREG_M = 16
# Plan floor: all estimators ≥ 1.03 on the required graph lanes.
GRAPH_WIN_FLOOR = 1.03
EST_FIELDS = (
    "pooled_speedup",
    "order_balanced_speedup",
    "ab_median_speedup",
    "ba_median_speedup",
)


def _series_estimators(series: list[dict[str, Any]]) -> list[dict[str, float]]:
    return [s["performance_estimates"] for s in series]


def _warm(torch, x, q, s, weight, weight_scale) -> None:
    """JIT-compile both arms (candidate + stock, leaf + region) BEFORE any
    capture. DeepGEMM JIT compilation inside a CUDA-graph capture is illegal."""
    _set_opt(True)
    _set_graph_only(False)  # exercise the candidate eagerly to compile it
    for _ in range(3):
        _candidate_leaf(torch, q, weight, s, weight_scale)
        _region(torch, x, weight, weight_scale)
    _set_opt(False)
    for _ in range(3):
        _stock_leaf(torch, q, weight, s, weight_scale)
        _region(torch, x, weight, weight_scale)
    torch.cuda.synchronize()


def _run_prefill_m(torch, device, m: int, args) -> dict[str, Any]:
    from sglang.srt.layers.glm52_opt.context import set_forward_mode
    from sglang.srt.layers.glm52_opt.dispatch import _HIT_COUNTS
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    ev: dict[str, Any] = {"m": m, "n": N, "k": K, "phase": "prefill"}
    inp = _build_inputs(torch, device, m)
    x, weight, weight_scale = inp["x"], inp["weight"], inp["weight_scale"]

    os.environ["SGLANG_GLM52_OPT_PROFILE"] = "e2e_candidates"
    os.environ["SGLANG_GLM52_OPT_OPS"] = "o_proj"
    set_forward_mode(ForwardMode.EXTEND, m)  # EXTEND -> phase "prefill"
    hit_key = f"fp8_gemm/fixed_nk:o_proj:prefill:m{m}"

    q, s = _quantize_act(torch, x)
    ev["x_scale_dtype"] = str(s.dtype)
    ev["x_scale_shape"] = list(s.shape)
    ev["x_scale_stride"] = list(s.stride())

    _set_opt(False)
    stock_leaf_out = _stock_leaf(torch, q, weight, s, weight_scale).clone()

    # A. eager, production graph-only on: decline (None), no hit.
    _set_opt(True)
    _set_graph_only(True)
    before = _HIT_COUNTS.get(hit_key, 0)
    decline = _candidate_leaf(torch, q, weight, s, weight_scale)
    torch.cuda.synchronize()
    ev["A_eager_graph_only_declines"] = {
        "returned_none": decline is None,
        "hit_delta": _HIT_COUNTS.get(hit_key, 0) - before,
    }

    # B. eager, diagnostic graph-only off: select candidate (tensor), hit fires.
    _set_graph_only(False)
    before = _HIT_COUNTS.get(hit_key, 0)
    diag = _candidate_leaf(torch, q, weight, s, weight_scale)
    torch.cuda.synchronize()
    ev["B_eager_diagnostic_selects"] = {
        "returned_tensor": isinstance(diag, torch.Tensor),
        "hit_delta": _HIT_COUNTS.get(hit_key, 0) - before,
    }
    ev["E_eager_max_abs_err"] = (
        float((diag - stock_leaf_out).abs().max().item())
        if isinstance(diag, torch.Tensor)
        else None
    )

    _warm(torch, x, q, s, weight, weight_scale)

    # C/D. Capture the candidate leaf under graph-only on and off; compare.
    _set_opt(True)
    captures: dict[str, dict[str, Any]] = {}
    for label, enabled in (("graph_only_on", True), ("graph_only_off", False)):
        _set_graph_only(enabled)
        captures[label] = _capture(
            torch, device, lambda: _candidate_leaf(torch, q, weight, s, weight_scale)
        )
    _set_opt(False)
    stock_cap = _capture(
        torch, device, lambda: _stock_leaf(torch, q, weight, s, weight_scale)
    )
    _set_opt(True)

    cand_ids = _gemm_identities(captures["graph_only_on"])
    stock_ids = _gemm_identities(stock_cap)
    ev["C_candidate_leaf_graph"] = {
        "node_count": captures["graph_only_on"]["node_count"],
        "kernel_node_count": len(cand_ids),
        "gemm_identities": cand_ids,
        "forbidden_nodes": captures["graph_only_on"]["forbidden_nodes"],
        "nvtx_symbol": CANDIDATE_NVTX_SYMBOL,
    }
    ev["C_stock_leaf_graph"] = {
        "node_count": stock_cap["node_count"],
        "kernel_node_count": len(stock_ids),
        "gemm_identities": stock_ids,
    }
    ev["C_candidate_differs_from_stock"] = cand_ids != stock_ids
    ev["D_capture_identical_on_off"] = {
        "node_count_equal": (
            captures["graph_only_on"]["node_count"]
            == captures["graph_only_off"]["node_count"]
        ),
        "identities_equal": (
            _gemm_identities(captures["graph_only_on"])
            == _gemm_identities(captures["graph_only_off"])
        ),
        "node_type_counts_equal": (
            captures["graph_only_on"]["node_type_counts"]
            == captures["graph_only_off"]["node_type_counts"]
        ),
    }

    # E. graph correctness vs stock (replay candidate leaf graph).
    captures["graph_only_on"]["graph"].replay()
    torch.cuda.synchronize()
    ev["E_graph_max_abs_err"] = float(
        (captures["graph_only_on"]["out"] - stock_leaf_out).abs().max().item()
    )

    # F. graph LEAF perf: candidate leaf graph vs stock leaf graph.
    cand_leaf_graph = captures["graph_only_on"]["graph"]
    ev["F_graph_leaf_series"] = [
        _time_alternating_series(
            torch,
            stock_cap["graph"].replay,
            cand_leaf_graph.replay,
            series_index=i,
            warmup=args.warmup,
            pairs=args.pairs,
        )
        for i in range(args.series)
    ]

    # G. graph CONTAINING-REGION perf: prefill o_proj linear apply (quant+GEMM).
    _set_opt(True)
    _set_graph_only(True)
    cand_region_cap = _capture(torch, device, lambda: _region(torch, x, weight, weight_scale))
    _set_opt(False)
    stock_region_cap = _capture(torch, device, lambda: _region(torch, x, weight, weight_scale))
    _set_opt(True)
    ev["G_region_node_types"] = {
        "candidate": cand_region_cap["node_type_counts"],
        "stock": stock_region_cap["node_type_counts"],
    }
    cand_region_cap["graph"].replay()
    stock_region_cap["graph"].replay()
    torch.cuda.synchronize()
    ev["G_region_max_abs_err"] = float(
        (cand_region_cap["out"] - stock_region_cap["out"]).abs().max().item()
    )
    ev["G_graph_region_series"] = [
        _time_alternating_series(
            torch,
            stock_region_cap["graph"].replay,
            cand_region_cap["graph"].replay,
            series_index=i,
            warmup=args.warmup,
            pairs=args.pairs,
        )
        for i in range(args.series)
    ]

    set_forward_mode(None)
    for cap in (*captures.values(), stock_cap, cand_region_cap, stock_region_cap):
        cap.pop("graph", None)
        cap.pop("out", None)
    del q, s, weight, weight_scale, x, stock_leaf_out
    gc.collect()
    torch.cuda.empty_cache()
    return ev


def _decode_nonreg_leaf(torch, device, m: int, args) -> dict[str, Any]:
    """Decode non-regression: the decode o_proj candidate must STILL select via
    the real m-gated dispatch (DECODE mode, m∈{16,32}) and still win + be exact
    on this GPU. Proves the prefill addition did not break decode dispatch."""
    from sglang.srt.layers.glm52_opt.context import set_forward_mode
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    inp = _build_inputs(torch, device, m)
    x, weight, weight_scale = inp["x"], inp["weight"], inp["weight_scale"]
    os.environ["SGLANG_GLM52_OPT_PROFILE"] = "e2e_candidates"
    os.environ["SGLANG_GLM52_OPT_OPS"] = "o_proj"
    set_forward_mode(ForwardMode.DECODE, m)

    q, s = _quantize_act(torch, x)
    _set_opt(False)
    stock_out = _stock_leaf(torch, q, weight, s, weight_scale).clone()
    _warm(torch, x, q, s, weight, weight_scale)

    _set_opt(True)
    _set_graph_only(True)  # capture-select the decode candidate via dispatch
    cand_cap = _capture(torch, device, lambda: _candidate_leaf(torch, q, weight, s, weight_scale))
    _set_opt(False)
    stock_cap = _capture(torch, device, lambda: _stock_leaf(torch, q, weight, s, weight_scale))
    _set_opt(True)

    cand_cap["graph"].replay()
    torch.cuda.synchronize()
    cand_ids = _gemm_identities(cand_cap)
    leaf_series = [
        _time_alternating_series(
            torch, stock_cap["graph"].replay, cand_cap["graph"].replay,
            series_index=i, warmup=args.warmup, pairs=args.pairs,
        )
        for i in range(args.series)
    ]
    med = sorted(
        ss["performance_estimates"]["order_balanced_speedup"] for ss in leaf_series
    )[len(leaf_series) // 2]
    out = {
        "m": m,
        "max_abs_err": float((cand_cap["out"] - stock_out).abs().max().item()),
        "candidate_differs_from_stock": cand_ids != _gemm_identities(stock_cap),
        "kernel_node_count": len(cand_ids),
        "leaf_obs": round(med, 4),
        "leaf_series": leaf_series,
    }
    set_forward_mode(None)
    for cap in (cand_cap, stock_cap):
        cap.pop("graph", None)
        cap.pop("out", None)
    del q, s, weight, weight_scale, x, stock_out
    gc.collect()
    torch.cuda.empty_cache()
    return out


def _direct_fixed_nk_leaf(torch, q, weight, s, weight_scale, m: int):
    """The fixed-N/K (compiled_dims='nk') candidate kernel called DIRECTLY, i.e.
    bypassing the registry M-gate. Used by the crossover diagnostic to time the
    device leaf at Ms outside the locked promotional set."""
    from sglang.srt.layers.glm52_opt.fp8_gemm import run_fp8_gemm

    out = q.new_empty((m, N), dtype=torch.bfloat16)
    ok, path = run_fp8_gemm(
        "o_proj", q, weight, s, weight_scale, out, BLOCK, "",
        phase="prefill", implementation="fixed_nk",
    )
    assert ok and path == "fixed_nk", (ok, path)
    return out


def _device_leaf_crossover(torch, device, m: int, args) -> dict[str, Any]:
    """Diagnostic (never gates): pure device leaf, fixed-N/K vs stock, at one M.
    Calls both kernels directly so the win→neutral transition can be timed below
    the promotional prefill range."""
    inp = _build_inputs(torch, device, m)
    x, weight, weight_scale = inp["x"], inp["weight"], inp["weight_scale"]
    q, s = _quantize_act(torch, x)

    # Warm both kernels directly (JIT compile outside capture).
    for _ in range(3):
        _direct_fixed_nk_leaf(torch, q, weight, s, weight_scale, m)
        _stock_leaf(torch, q, weight, s, weight_scale)
    torch.cuda.synchronize()

    cand_cap = _capture(
        torch, device, lambda: _direct_fixed_nk_leaf(torch, q, weight, s, weight_scale, m)
    )
    stock_cap = _capture(
        torch, device, lambda: _stock_leaf(torch, q, weight, s, weight_scale)
    )
    cand_cap["graph"].replay()
    stock_cap["graph"].replay()
    torch.cuda.synchronize()
    stock_ref = _stock_leaf(torch, q, weight, s, weight_scale)
    leaf_series = [
        _time_alternating_series(
            torch, stock_cap["graph"].replay, cand_cap["graph"].replay,
            series_index=i, warmup=args.warmup, pairs=args.pairs,
        )
        for i in range(1)
    ]
    out = {
        "m": m,
        "max_abs_err": float((cand_cap["out"] - stock_ref).abs().max().item()),
        "leaf_obs": round(
            leaf_series[0]["performance_estimates"]["order_balanced_speedup"], 4
        ),
    }
    for cap in (cand_cap, stock_cap):
        cap.pop("graph", None)
        cap.pop("out", None)
    del q, s, weight, weight_scale, x, stock_ref
    gc.collect()
    torch.cuda.empty_cache()
    return out


def run(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("o_proj prefill graph-only contract requires a CUDA device")
    device = torch.device("cuda:0")

    # Only the audited shapes compile on demand; the server-wide JIT precompile
    # enumeration (thousands of M) would burn the lease + scarce disk.
    os.environ.setdefault("SGLANG_JIT_DEEPGEMM_PRECOMPILE", "0")
    from sglang.srt.layers.deep_gemm_wrapper import compile_utils

    compile_utils._ENABLE_JIT_DEEPGEMM_PRECOMPILE = False

    from sglang.srt.layers import deep_gemm_wrapper

    evidence: dict[str, Any] = {
        "contract": "glm52-o-proj-prefill-graph-only-gpu-v1",
        "op": "o_proj",
        "phase": "prefill",
        "n": N,
        "k": K,
        "m_values": list(M_VALUES),
        "crossover_diagnostic_ms": list(CROSSOVER_MS),
        "decode_nonreg_m": DECODE_NONREG_M,
        "graph_only_env": GRAPH_ONLY_ENV,
        "candidate_nvtx_symbol": CANDIDATE_NVTX_SYMBOL,
        "graph_win_floor": GRAPH_WIN_FLOOR,
        "gpu_uuid": _gpu_uuid(torch),
        "physical_gpu": os.environ.get("GLM52_PHYSICAL_GPU", ""),
        "torch_version": torch.__version__,
        "deepgemm_scale_ue8m0": bool(
            getattr(deep_gemm_wrapper, "DEEPGEMM_SCALE_UE8M0", False)
        ),
        "enable_jit_deepgemm": bool(
            getattr(deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", False)
        ),
    }
    # Gate Ms (full A–G lanes).
    evidence["by_m"] = {
        str(m): _run_prefill_m(torch, device, m, args) for m in M_VALUES
    }
    # Decode non-regression on this same GPU (candidate must still win + be exact).
    evidence["decode_nonreg"] = _decode_nonreg_leaf(
        torch, device, DECODE_NONREG_M, args
    )
    # Crossover diagnostic (never gates): win→neutral transition below promo range.
    evidence["crossover"] = {
        str(m): _device_leaf_crossover(torch, device, m, args) for m in CROSSOVER_MS
    }
    return evidence


def audit(evidence: dict[str, Any]) -> dict[str, Any]:
    """Split integrity (measurement-validity) from the win gate (disposition).

    Returns {"integrity_failures": [...], "win_gate_met": bool, "win_notes": [...]}.
    A non-empty integrity list means the run is INVALID (fix and re-measure).
    win_gate_met False with empty integrity is an honest no-replacement.
    """
    integrity: list[str] = []
    win_notes: list[str] = []
    win_gate_met = True

    if evidence.get("gpu_uuid", "unknown") in ("", "unknown"):
        integrity.append("gpu: no resolvable GPU uuid recorded")
    if not evidence.get("deepgemm_scale_ue8m0"):
        integrity.append(
            "abi: DEEPGEMM_SCALE_UE8M0 is False — not the packed-UE8M0 production path"
        )

    for m_key, ev in evidence["by_m"].items():
        tag = f"M{m_key}"
        if ev.get("x_scale_dtype") != "torch.int32":
            integrity.append(f"{tag} abi: x_scale dtype {ev.get('x_scale_dtype')} != int32")
        if tuple(ev.get("x_scale_stride", ())) != (1, int(m_key)):
            integrity.append(
                f"{tag} abi: x_scale stride {ev.get('x_scale_stride')} != (1,{m_key})"
            )
        a = ev["A_eager_graph_only_declines"]
        if not a["returned_none"] or a["hit_delta"] != 0:
            integrity.append(f"{tag} A: eager graph-only did not decline before launch")
        b = ev["B_eager_diagnostic_selects"]
        if not b["returned_tensor"] or b["hit_delta"] != 1:
            integrity.append(f"{tag} B: diagnostic eager did not select the candidate")
        c = ev["C_candidate_leaf_graph"]
        if c["kernel_node_count"] != 1 or c["forbidden_nodes"]:
            integrity.append(f"{tag} C: candidate leaf graph is not exactly one clean GEMM node")
        if not ev["C_candidate_differs_from_stock"]:
            integrity.append(f"{tag} C: candidate GEMM identity equals stock (stock relabeled)")
        if not all(ev["D_capture_identical_on_off"].values()):
            integrity.append(f"{tag} D: captured leaf differs between graph-only settings")
        if ev.get("E_eager_max_abs_err") not in (0.0, 0):
            integrity.append(f"{tag} E: eager candidate != stock (err={ev.get('E_eager_max_abs_err')})")
        if ev.get("E_graph_max_abs_err") not in (0.0, 0):
            integrity.append(f"{tag} E: graph candidate != stock (err={ev.get('E_graph_max_abs_err')})")
        if ev.get("G_region_max_abs_err") not in (0.0, 0):
            integrity.append(f"{tag} E: graph region candidate != stock (err={ev.get('G_region_max_abs_err')})")

        # WIN gate (disposition, not validity): leaf + region ≥ floor, all series.
        for lane, key in (("leaf", "F_graph_leaf_series"), ("region", "G_graph_region_series")):
            for i, est in enumerate(_series_estimators(ev[key])):
                for f in EST_FIELDS:
                    v = est[f]
                    if not math.isfinite(v) or v < GRAPH_WIN_FLOOR:
                        win_gate_met = False
                        win_notes.append(f"{tag} {lane} series {i} {f}={v:.4f} < {GRAPH_WIN_FLOOR}")

    # Decode non-regression is an INTEGRITY gate: the prefill change must not
    # break decode. Decode's known leaf win is ~1.39× (huge margin over 1.03).
    d = evidence["decode_nonreg"]
    if d.get("max_abs_err") not in (0.0, 0):
        integrity.append(f"decode-nonreg: candidate != stock (err={d.get('max_abs_err')})")
    if not d.get("candidate_differs_from_stock"):
        integrity.append("decode-nonreg: candidate GEMM identity equals stock")
    worst_decode = min(
        est[f] for est in _series_estimators(d["leaf_series"]) for f in EST_FIELDS
    )
    if not math.isfinite(worst_decode) or worst_decode < GRAPH_WIN_FLOOR:
        integrity.append(
            f"decode-nonreg: decode leaf regressed ({worst_decode:.4f} < {GRAPH_WIN_FLOOR})"
        )
    return {
        "integrity_failures": integrity,
        "win_gate_met": win_gate_met,
        "win_notes": win_notes,
    }


def _summary(evidence: dict[str, Any]) -> dict[str, Any]:
    def med(series):
        vals = [s["performance_estimates"]["order_balanced_speedup"] for s in series]
        return round(sorted(vals)[len(vals) // 2], 4)

    out: dict[str, Any] = {"prefill": {}, "crossover": {}}
    for m_key, ev in evidence["by_m"].items():
        out["prefill"][f"M{m_key}"] = {
            "graph_leaf_obs": med(ev["F_graph_leaf_series"]),
            "graph_region_obs": med(ev["G_graph_region_series"]),
        }
    for m_key, cx in evidence["crossover"].items():
        out["crossover"][f"M{m_key}"] = cx["leaf_obs"]
    out["decode_nonreg_M16_leaf_obs"] = evidence["decode_nonreg"]["leaf_obs"]
    return out


def _disposition(audit_result: dict[str, Any]) -> str:
    if audit_result["integrity_failures"]:
        return "invalid"
    return (
        "external-acceptance-candidate"
        if audit_result["win_gate_met"]
        else "no-replacement"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", type=int, default=3)
    parser.add_argument("--pairs", type=int, default=40)
    parser.add_argument("--warmup", type=int, default=6)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    evidence = run(args)
    audit_result = audit(evidence)
    evidence["audit"] = audit_result
    evidence["disposition"] = _disposition(audit_result)
    evidence["summary"] = _summary(evidence)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "disposition": evidence["disposition"],
        "gpu_uuid": evidence["gpu_uuid"],
        "summary": evidence["summary"],
        "integrity_failures": audit_result["integrity_failures"],
        "win_notes": audit_result["win_notes"][:8],
    }, indent=2))
    # Exit 0 for any VALID measurement (candidate or no-replacement); non-zero
    # only when the measurement itself is invalid and must be re-run.
    return 0 if not audit_result["integrity_failures"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
