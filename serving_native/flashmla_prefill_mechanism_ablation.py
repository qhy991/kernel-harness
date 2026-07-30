"""Mechanism ablation for the FlashMLA prefill port -- attribution, not promotion.

``p1_consumer_scale`` is not one change.  It is the decode campaign's
``b3_b5`` composite (direct packed E4M3x2 -> BF16x2 conversion + the exact
V32/top-k-2048/page-64/no-extra/no-sink specialization) **plus** the
consumer-side scale gather that relocates a scattered global round trip off the
index warp's critical path.  At decode, ``b3_b5`` alone was measured and
rejected; only the relocation carried it past the floor.

Measuring only ``p1`` against stock at prefill therefore cannot distinguish
"the accepted decode mechanism transfers to prefill" from "b3_b5's arithmetic
happens to pay off at large batch".  This script times all four arms in one
process on one leased B200 and reports the decomposition.

Neither ``identity`` nor ``b3_b5_native_exact`` is a promotable candidate; both
are controls.  Nothing here changes the dispatch policy.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from serving_native.flashmla_prefill_leaf_gpu_contract import (  # noqa: E402
    _bitexact,
    _capture,
    _load_provider,
    _provider_call,
    _stock_call,
)
from serving_native.flashmla_prefill_roofline_screen import (  # noqa: E402
    _build_inputs,
    _gpu_uuid,
)
from serving_native.moe_w2_graph_only_gpu_contract import (  # noqa: E402
    _time_alternating_series,
)

ARMS = ("identity", "b3_b5_native_exact", "p1_consumer_scale")


def _lane(torch, ref, cand, *, series: int, pairs: int, warmup: int):
    runs = [
        _time_alternating_series(
            torch,
            lambda: ref.replay(),
            lambda: cand.replay(),
            series_index=i,
            warmup=warmup,
            pairs=pairs,
        )
        for i in range(series)
    ]
    ests = [r["performance_estimates"] for r in runs]
    keys = (
        "pooled_speedup",
        "order_balanced_speedup",
        "ab_median_speedup",
        "ba_median_speedup",
    )
    return {
        "estimates": ests,
        "min_estimator": min(min(e[k] for k in keys) for e in ests),
        "max_estimator": max(max(e[k] for k in keys) for e in ests),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    props = torch.cuda.get_device_properties(0)
    buckets = tuple(args.m)

    providers = {
        name: _load_provider(name, buckets, name[:6]) for name in ARMS
    }
    for provider in providers.values():
        provider.initialize(gpu_id=0)

    report: dict[str, Any] = {
        "gpu": props.name,
        "gpu_uuid": _gpu_uuid(torch),
        "buckets": list(buckets),
        "ctx": args.ctx,
        "arms": {
            name: {
                "role": p.PROVIDER_INFO["role"],
                "build_id": p.PROVIDER_INFO["build_id"][:16],
                "module": p.PROVIDER_INFO["module_name"],
            }
            for name, p in providers.items()
        },
        "lanes": {},
        "failures": [],
    }
    ids = {p.PROVIDER_INFO["build_id"] for p in providers.values()}
    if len(ids) != len(providers):
        report["failures"].append("two ablation arms resolved to the same build")

    for m in buckets:
        key = f"M{m}"
        inp = _build_inputs(torch, device, m, args.ctx, "causal_local")
        stock_graph, stock_out = _capture(torch, lambda: _stock_call(inp))
        graphs, outs = {}, {}
        for name, provider in providers.items():
            graphs[name], outs[name] = _capture(
                torch, lambda p=provider: _provider_call(p, inp)
            )
        for name in ARMS:
            graphs[name].replay()
        stock_graph.replay()
        torch.cuda.synchronize()

        lane: dict[str, Any] = {"bit_exact_vs_stock": {}}
        for name in ARMS:
            res = _bitexact(torch, outs[name][0], stock_out[0])
            lane["bit_exact_vs_stock"][name] = res["bit_exact"]
            if not res["bit_exact"]:
                report["failures"].append(f"{key}/{name} not bit-exact vs stock")

        kw = dict(series=args.series, pairs=args.pairs, warmup=args.warmup)
        lane["null"] = _lane(
            torch, graphs["identity"], graphs["identity"], **kw
        )
        lane["identity_vs_stock"] = _lane(
            torch, stock_graph, graphs["identity"], **kw
        )
        lane["b3_b5_vs_stock"] = _lane(
            torch, stock_graph, graphs["b3_b5_native_exact"], **kw
        )
        lane["p1_vs_stock"] = _lane(
            torch, stock_graph, graphs["p1_consumer_scale"], **kw
        )
        lane["b3_b5_vs_identity"] = _lane(
            torch, graphs["identity"], graphs["b3_b5_native_exact"], **kw
        )
        lane["p1_vs_b3_b5"] = _lane(
            torch, graphs["b3_b5_native_exact"], graphs["p1_consumer_scale"], **kw
        )
        report["lanes"][key] = lane
        print(
            f"{key}: p1/stock {lane['p1_vs_stock']['min_estimator']:.4f}"
            f"-{lane['p1_vs_stock']['max_estimator']:.4f} | "
            f"b3b5/stock {lane['b3_b5_vs_stock']['min_estimator']:.4f}"
            f"-{lane['b3_b5_vs_stock']['max_estimator']:.4f} | "
            f"p1/b3b5 {lane['p1_vs_b3_b5']['min_estimator']:.4f}"
            f"-{lane['p1_vs_b3_b5']['max_estimator']:.4f} | "
            f"null {lane['null']['min_estimator']:.4f}"
            f"-{lane['null']['max_estimator']:.4f}",
            flush=True,
        )
        del stock_graph, graphs, outs, stock_out, inp
        torch.cuda.empty_cache()

    report["pass"] = not report["failures"]
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, nargs="*", default=[2048, 4096])
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--series", type=int, default=3)
    ap.add_argument("--pairs", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    report = run(args)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
        print(f"wrote {args.out}", flush=True)
    print("PASS" if report["pass"] else f"FAIL: {report['failures']}", flush=True)
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
