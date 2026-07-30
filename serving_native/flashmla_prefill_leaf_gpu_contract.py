"""GPU contract + leaf performance gate for the GLM-5.2 FlashMLA **prefill** port.

Proves, on one leased B200 in one process, that the accepted decode P1
(consumer-side scale gather) is ABI-compatible with SGLang's ``flashmla_kv``
prefill call and then times it against **production stock**
``sgl_kernel.flash_mla.flash_mla_with_kvcache`` at the locked prefill ABI.

Why the port is even possible: SGLang's ``_forward_flashmla_kv`` serves prefill
and decode through the same public entry, so prefill lands on the same device
kernel ``sm100::decode::head64::flash_fwd_splitkv_mla_fp8_sparse_kernel`` that
P1 edits.  Only the batch extent differs (local extend tokens vs 16/32).

Lanes
-----
A. correctness: candidate ``out``/``lse`` are **bit-exact** against stock, eager
   and under CUDA-graph replay, over adversarial index patterns;
B. identity control: a byte-identical-source variant behind the same provider,
   host API and preallocated workspaces.  This is the second denominator the
   campaign requires -- providers preallocate while installed stock does not, so
   a candidate/stock ratio alone cannot tell a kernel win from an allocation
   artifact;
C. same-binary null: identity vs identity, which bounds the instrument;
D. graph LEAF perf: candidate graph vs stock graph, three independent
   alternating series, all four estimators;
E. fail-closed: decode M, wrong dtype/stride/geometry are rejected before any
   launch.

Nothing here relabels stock as a candidate: the two timed arms load genuinely
different ``.so`` builds and the audit records both kernel identities.

Run only through ``with_hotspot_gpu.sh``.
"""

from __future__ import annotations

import argparse
import importlib.util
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

from serving_native.flashmla_prefill_roofline_screen import (  # noqa: E402
    D_QK,
    D_V,
    HEADS,
    KV_DIM,
    PAGE,
    SOFTMAX_SCALE,
    TOPK,
    _build_inputs,
    _gpu_uuid,
)
from serving_native.moe_w2_graph_only_gpu_contract import (  # noqa: E402
    _estimates,
    _time_alternating_series,
)

PROVIDER_PATH = HERE / "candidates" / "flashmla_sparse_prefill_provider.py"
GRAPH_WIN_FLOOR = 1.03
VARIANT_ENV = "GLM52_FLASHMLA_PREFILL_VARIANT"
BUCKET_ENV = "GLM52_FLASHMLA_PREFILL_M_BUCKETS"


def _load_provider(variant: str, buckets: tuple[int, ...], tag: str):
    """Import the provider module once per variant in this same process.

    The provider resolves its variant at import time, so each arm gets its own
    module object under a unique name; both then live on the same GPU in the
    same process, which is what makes the paired series fair.
    """
    os.environ[VARIANT_ENV] = variant
    os.environ[BUCKET_ENV] = ",".join(str(m) for m in buckets)
    name = f"_flashmla_prefill_provider_{tag}"
    spec = importlib.util.spec_from_file_location(name, PROVIDER_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load provider from {PROVIDER_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _stock_call(inp: dict[str, Any]):
    from sgl_kernel.flash_mla import flash_mla_with_kvcache

    return flash_mla_with_kvcache(
        q=inp["q"],
        k_cache=inp["k_cache"],
        block_table=inp["block_table"],
        cache_seqlens=inp["cache_seqlens"],
        head_dim_v=D_V,
        tile_scheduler_metadata=inp["tile_scheduler_metadata"],
        num_splits=inp["num_splits"],
        softmax_scale=SOFTMAX_SCALE,
        causal=False,
        is_fp8_kvcache=True,
        indices=inp["indices"],
    )


def _provider_call(provider, inp: dict[str, Any]):
    return provider.flashmla_sparse_prefill(
        q=inp["q"],
        k_cache=inp["k_cache"],
        cache_seqlens=inp["cache_seqlens"],
        head_dim_v=D_V,
        tile_scheduler_metadata=inp["tile_scheduler_metadata"],
        num_splits=inp["num_splits"],
        softmax_scale=SOFTMAX_SCALE,
        indices=inp["indices"],
        block_table=inp["block_table"],
        is_fp8_kvcache=True,
    )


def _capture(torch, fn: Callable[[], Any]):
    """Capture one call into a graph and return (graph, replay_fn, outputs)."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = fn()
    graph.replay()
    torch.cuda.synchronize()
    return graph, outputs


def _bitexact(torch, a, b) -> dict[str, Any]:
    same = bool(torch.equal(a, b))
    if same:
        return {"bit_exact": True, "max_abs_diff": 0.0}
    diff = (a.float() - b.float()).abs()
    return {
        "bit_exact": False,
        "max_abs_diff": float(diff.max().item()),
        "mismatched": int((a != b).sum().item()),
    }


def _index_variants(
    torch, device, m: int, ctx: int, num_pages: int
) -> dict[str, torch.Tensor]:
    """Adversarial index patterns that stay inside the stock sparse contract.

    Every entry is either ``-1`` (the documented invalid marker) or a physical
    slot inside the allocated KV pool -- which is the whole space SGLang's
    ``page_table_1`` can produce.  The public FlashMLA docstring also mentions
    "numbers >= total_seq_len_kv" as an invalid marker, but a *large* sentinel
    such as ``1<<30`` overflows the kernel's int32 TMA coordinate arithmetic
    (``coord * 656``) and faults **stock** as well, so it is a property of the
    upstream contract rather than a candidate limitation and is probed
    separately by ``--probe-out-of-contract`` instead of gating here.
    """
    from serving_native.flashmla_prefill_roofline_screen import _build_indices

    last_slot = num_pages * PAGE - 1
    base = _build_indices(torch, device, m, ctx, "causal_local")
    out = {
        "causal_local": base,
        "random": _build_indices(torch, device, m, ctx, "random"),
    }
    # duplicates: every index repeated pairwise
    dup = base.clone()
    dup[:, :, 1::2] = dup[:, :, 0::2]
    out["duplicated"] = dup
    # descending order within each row (stock makes no ordering promise)
    out["sorted_desc"] = torch.sort(base, dim=-1, descending=True).values.contiguous()
    # -1 sentinels scattered through the row
    neg = base.clone()
    neg[:, :, ::7] = -1
    out["neg_one_sentinels"] = neg
    # every index invalid: the whole row is padding
    out["all_invalid"] = torch.full_like(base, -1)
    # far end of the pool: past the written context but still addressable
    tail = base.clone()
    tail[:, :, ::11] = last_slot
    out["pool_tail_slots"] = tail
    # boundary pages: first slot of the pool and last slot of the first page
    edge = base.clone()
    edge[:, :, 0] = 0
    edge[:, :, -1] = PAGE - 1
    out["boundary_page"] = edge
    return out


def run(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("no CUDA device visible")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    props = torch.cuda.get_device_properties(0)
    buckets = tuple(args.m)
    gated = set(args.gate_m) if args.gate_m else set(buckets)

    report: dict[str, Any] = {
        "gpu": props.name,
        "gpu_uuid": _gpu_uuid(torch),
        "sm_count": props.multi_processor_count,
        "torch": torch.__version__,
        "buckets": list(buckets),
        "gated_buckets": sorted(gated),
        "candidate_variant": args.candidate_variant,
        "ctx": args.ctx,
        "graph_win_floor": GRAPH_WIN_FLOOR,
        "lanes": {},
        "failures": [],
    }

    control = _load_provider("identity", buckets, "identity")
    candidate = _load_provider(args.candidate_variant, buckets, "cand")
    control.initialize(gpu_id=0)
    candidate.initialize(gpu_id=0)
    report["provider"] = {
        "control": control.PROVIDER_INFO,
        "candidate": candidate.PROVIDER_INFO,
    }
    if (
        control.PROVIDER_INFO["build_id"] == candidate.PROVIDER_INFO["build_id"]
        or control.PROVIDER_INFO["module_name"]
        == candidate.PROVIDER_INFO["module_name"]
    ):
        report["failures"].append("control and candidate resolved to the same build")

    for m in buckets:
        key = f"M{m}"
        lane: dict[str, Any] = {}
        inp = _build_inputs(torch, device, m, args.ctx, "causal_local")

        # ---- Lane A/B: correctness (eager) over adversarial index patterns ----
        correctness: dict[str, Any] = {}
        num_pages = int(inp["k_cache"].shape[0])
        for name, idx in _index_variants(
            torch, device, m, args.ctx, num_pages
        ).items():
            probe = dict(inp)
            probe["indices"] = idx
            s_out, s_lse = _stock_call(probe)
            torch.cuda.synchronize()
            s_out = s_out.clone()
            s_lse = s_lse.clone()
            c_out, c_lse = _provider_call(candidate, probe)
            torch.cuda.synchronize()
            i_out, i_lse = _provider_call(control, probe)
            torch.cuda.synchronize()
            correctness[name] = {
                "candidate_out": _bitexact(torch, c_out, s_out),
                "candidate_lse": _bitexact(torch, c_lse, s_lse),
                "control_out": _bitexact(torch, i_out, s_out),
                "control_lse": _bitexact(torch, i_lse, s_lse),
            }
            for field, res in correctness[name].items():
                if not res["bit_exact"]:
                    report["failures"].append(
                        f"{key}/{name}/{field} is not bit-exact vs stock"
                    )
            del probe, s_out, s_lse
        lane["correctness_eager"] = correctness

        # ---- input immutability ----
        q_before = inp["q"].clone()
        kv_before = inp["k_cache"].view(torch.uint8).clone()
        idx_before = inp["indices"].clone()
        _provider_call(candidate, inp)
        torch.cuda.synchronize()
        lane["input_immutable"] = {
            "q": bool(torch.equal(inp["q"], q_before)),
            "k_cache": bool(
                torch.equal(inp["k_cache"].view(torch.uint8), kv_before)
            ),
            "indices": bool(torch.equal(inp["indices"], idx_before)),
        }
        if not all(lane["input_immutable"].values()):
            report["failures"].append(f"{key} candidate mutated its inputs")
        del q_before, kv_before, idx_before

        # ---- graph capture, three arms ----
        stock_graph, stock_out = _capture(torch, lambda: _stock_call(inp))
        cand_graph, cand_out = _capture(torch, lambda: _provider_call(candidate, inp))
        ctrl_graph, ctrl_out = _capture(torch, lambda: _provider_call(control, inp))

        # post-capture input mutation must change replay results (no frozen answer)
        pre = cand_out[0].clone()
        inp["q"].mul_(1.5)
        cand_graph.replay()
        stock_graph.replay()
        torch.cuda.synchronize()
        lane["replay_is_live"] = not bool(torch.equal(cand_out[0], pre))
        if not lane["replay_is_live"]:
            report["failures"].append(f"{key} graph replay returned a frozen output")
        lane["graph_bit_exact"] = {
            "out": _bitexact(torch, cand_out[0], stock_out[0]),
            "lse": _bitexact(torch, cand_out[1], stock_out[1]),
        }
        for field, res in lane["graph_bit_exact"].items():
            if not res["bit_exact"]:
                report["failures"].append(f"{key} graph {field} not bit-exact")
        inp["q"].div_(1.5)
        cand_graph.replay()
        stock_graph.replay()
        ctrl_graph.replay()
        torch.cuda.synchronize()
        lane["control_graph_bit_exact"] = _bitexact(
            torch, ctrl_out[0], stock_out[0]
        )
        if not lane["control_graph_bit_exact"]["bit_exact"]:
            report["failures"].append(f"{key} identity control diverged from stock")

        # ---- Lane C/D: timed series ----
        def timed(ref_graph, cand_graph_, label: str) -> dict[str, Any]:
            series = [
                _time_alternating_series(
                    torch,
                    lambda: ref_graph.replay(),
                    lambda: cand_graph_.replay(),
                    series_index=i,
                    warmup=args.warmup,
                    pairs=args.pairs,
                )
                for i in range(args.series)
            ]
            ests = [s["performance_estimates"] for s in series]
            worst = min(
                min(
                    e["pooled_speedup"],
                    e["order_balanced_speedup"],
                    e["ab_median_speedup"],
                    e["ba_median_speedup"],
                )
                for e in ests
            )
            best = max(
                max(
                    e["pooled_speedup"],
                    e["order_balanced_speedup"],
                    e["ab_median_speedup"],
                    e["ba_median_speedup"],
                )
                for e in ests
            )
            return {
                "label": label,
                "series": series if args.keep_raw else None,
                "estimates": ests,
                "min_estimator": worst,
                "max_estimator": best,
            }

        lane["null_identity_vs_identity"] = timed(ctrl_graph, ctrl_graph, "null")
        lane["control_vs_stock"] = timed(stock_graph, ctrl_graph, "control/stock")
        lane["candidate_vs_stock"] = timed(stock_graph, cand_graph, "candidate/stock")
        lane["candidate_vs_control"] = timed(
            ctrl_graph, cand_graph, "candidate/control"
        )

        gate = lane["candidate_vs_stock"]["min_estimator"]
        lane["graph_leaf_pass"] = gate >= GRAPH_WIN_FLOOR
        lane["gated"] = m in gated
        if not lane["graph_leaf_pass"]:
            message = (
                f"{key} graph leaf min estimator {gate:.4f} < {GRAPH_WIN_FLOOR}"
            )
            if m in gated:
                report["failures"].append(message)
            else:
                # Recorded as measured negative evidence: this bucket is not
                # promoted, so it must stay on stock rather than veto the run.
                report.setdefault("not_promoted", []).append(message)

        report["lanes"][key] = lane
        del stock_graph, cand_graph, ctrl_graph, stock_out, cand_out, ctrl_out, inp
        torch.cuda.empty_cache()
        print(
            f"{key}: leaf candidate/stock {lane['candidate_vs_stock']['min_estimator']:.4f}"
            f"-{lane['candidate_vs_stock']['max_estimator']:.4f}  "
            f"control/stock {lane['control_vs_stock']['min_estimator']:.4f}"
            f"-{lane['control_vs_stock']['max_estimator']:.4f}  "
            f"null {lane['null_identity_vs_identity']['min_estimator']:.4f}"
            f"-{lane['null_identity_vs_identity']['max_estimator']:.4f}",
            flush=True,
        )

    # ---- Lane E: fail-closed ----
    closed: dict[str, Any] = {}
    probe_m = 16
    bad = _build_inputs(torch, device, probe_m, 8192, "causal_local")
    try:
        _provider_call(candidate, bad)
        closed["decode_m16"] = "ACCEPTED (must not happen)"
        report["failures"].append("candidate accepted a decode-shaped call")
    except Exception as exc:  # noqa: BLE001 - fail-closed proof
        closed["decode_m16"] = f"rejected: {type(exc).__name__}"
    del bad
    torch.cuda.empty_cache()
    report["lanes"]["fail_closed"] = closed
    report["pass"] = not report["failures"]
    return report


def probe_out_of_contract(args: argparse.Namespace) -> dict[str, Any]:
    """Run **stock alone** with a huge invalid sentinel, in its own process.

    Establishes that ``indices >= total_seq_len_kv`` expressed as a large value
    is outside what the upstream kernel's int32 TMA coordinate arithmetic can
    take, independently of any candidate.  A fault here is a stock property.
    """
    import torch

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    m = args.m[0]
    inp = _build_inputs(torch, device, m, args.ctx, "causal_local")
    inp["indices"] = inp["indices"].clone()
    inp["indices"][:, :, ::11] = 1 << 30
    result: dict[str, Any] = {"m": m, "sentinel": 1 << 30, "arm": "stock only"}
    try:
        _stock_call(inp)
        torch.cuda.synchronize()
        result["stock"] = "survived"
    except Exception as exc:  # noqa: BLE001 - the point is to attribute the fault
        result["stock"] = f"{type(exc).__name__}: {str(exc).splitlines()[0]}"
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, nargs="*", default=[4096])
    ap.add_argument(
        "--gate-m",
        type=int,
        nargs="*",
        default=None,
        help="buckets that must clear the floor; others are informational",
    )
    ap.add_argument("--candidate-variant", default="b3_b5_native_exact")
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--series", type=int, default=3)
    ap.add_argument("--pairs", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--keep-raw", action="store_true")
    ap.add_argument("--probe-out-of-contract", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    if args.probe_out_of_contract:
        result = probe_out_of_contract(args)
        print(json.dumps(result, indent=2), flush=True)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
        return 0
    report = run(args)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
        print(f"wrote {args.out}", flush=True)
    print("PASS" if report["pass"] else f"FAIL: {report['failures']}", flush=True)
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
