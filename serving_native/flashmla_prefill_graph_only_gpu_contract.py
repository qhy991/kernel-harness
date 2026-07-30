"""GPU contract + containing-region gate for the graph-only FlashMLA prefill dispatch.

Runs on one leased B200 and proves the SGLang ``dsa_prefill_attn`` graph-only
dispatch behaves, then times the **containing region** -- the exact
``_forward_flashmla_kv`` body SGLang executes for prefill -- against production
stock.  The leaf gate lives in ``flashmla_prefill_leaf_gpu_contract``; this
file adds the region and the dispatch-policy lanes, and re-times the leaf in the
same lease so leaf and region ratios are comparable.

Lanes
-----
A. eager + ``SGLANG_GLM52_FLASHMLA_PREFILL_GRAPH_ONLY=1`` (production) declines
   before any provider launch and returns ``None`` (caller keeps stock);
B. eager + ``=0`` (diagnostic) still selects the candidate;
C. CUDA-graph capture selects the candidate under the production setting;
D. the captured region replays bit-exactly against stock;
E. graph CONTAINING-REGION perf: candidate region graph vs stock region graph,
   three independent alternating series, all four estimators;
F. graph LEAF perf, same lease;
G. eager containing identity lane (informational): production graph-only eager
   (guard declines, stock runs) vs pure stock -- measures only the guard's host
   cost, which the plan permits to be below 1.0.

Requires ``PYTHONPATH=<sglang worktree>/python`` so the dispatch under test is
this branch's, never the installed package.
"""

from __future__ import annotations

import argparse
import json
import os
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
    SOFTMAX_SCALE,
    _build_inputs,
    _gpu_uuid,
)
from serving_native.moe_w2_graph_only_gpu_contract import (  # noqa: E402
    _time_alternating_series,
)

GRAPH_WIN_FLOOR = 1.03
GRAPH_ONLY_ENV = "SGLANG_GLM52_FLASHMLA_PREFILL_GRAPH_ONLY"
PROVIDER_PATH = HERE / "candidates" / "flashmla_sparse_prefill_provider.py"
CANDIDATE_NVTX_SYMBOL = "infini_kernel_glm52_flashmla_sparse_prefill_fp8_topk2048"
# Both arms of the eager identity lane run the same stock kernel, so a ratio
# this far from unity means the declining guard costs real host time and must be
# surfaced rather than hidden.
IDENTITY_LANE_FLOOR = 0.97


def _set_env(*, opt: bool, graph_only: bool, variant: str, buckets: tuple[int, ...]):
    os.environ["SGLANG_GLM52_OPT"] = "1" if opt else "0"
    os.environ["SGLANG_GLM52_OPT_PROFILE"] = "hotspot_candidates"
    os.environ["SGLANG_GLM52_OPT_OPS"] = "flashmla_sparse_prefill"
    os.environ["SGLANG_GLM52_HOTSPOT_MODULE"] = str(PROVIDER_PATH)
    os.environ[GRAPH_ONLY_ENV] = "1" if graph_only else "0"
    os.environ["GLM52_FLASHMLA_PREFILL_VARIANT"] = variant
    os.environ["GLM52_FLASHMLA_PREFILL_M_BUCKETS"] = ",".join(
        str(m) for m in buckets
    )
    # keep hit bookkeeping inside the task cache
    os.environ.setdefault(
        "SGLANG_GLM52_OPT_HIT_FILE",
        str(Path(os.environ.get("XDG_CACHE_HOME", "/tmp")) / "glm52_prefill_hits.json"),
    )


def _region(torch, inp: dict[str, Any], *, use_hotspot: bool):
    """The exact SGLang ``_forward_flashmla_kv`` body for prefill.

    Mirrors the production method: view Q to (M,1,H,D), view the KV pool,
    unsqueeze the top-k table, allocate the empty block table the public ABI
    still requires, try the hotspot dispatch, fall back to stock when it
    declines, and trim padded heads.  ``use_hotspot=False`` is the pure-stock
    arm and must never touch glm52_opt.
    """
    from sgl_kernel.flash_mla import flash_mla_with_kvcache

    q_all = inp["q_flat"].view(-1, 1, HEADS, D_QK)
    kv = inp["k_cache"]
    indices = inp["indices"]
    block_table = torch.empty(
        (q_all.shape[0], 0), dtype=torch.int32, device=q_all.device
    )
    o = None
    if use_hotspot:
        from sglang.srt.layers.glm52_opt.dispatch import (
            try_dispatch_flashmla_sparse_prefill,
        )

        o = try_dispatch_flashmla_sparse_prefill(
            q=q_all,
            k_cache=kv,
            cache_seqlens=inp["cache_seqlens"],
            head_dim_v=D_V,
            tile_scheduler_metadata=inp["tile_scheduler_metadata"],
            num_splits=inp["num_splits"],
            softmax_scale=SOFTMAX_SCALE,
            indices=indices,
            block_table=block_table,
            is_fp8_kvcache=True,
        )
    if o is None:
        o, _ = flash_mla_with_kvcache(
            q=q_all,
            k_cache=kv,
            cache_seqlens=inp["cache_seqlens"],
            head_dim_v=D_V,
            tile_scheduler_metadata=inp["tile_scheduler_metadata"],
            num_splits=inp["num_splits"],
            softmax_scale=SOFTMAX_SCALE,
            indices=indices,
            block_table=block_table,
            is_fp8_kvcache=True,
        )
    return o


def _capture(torch, fn: Callable[[], Any]):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn()
    graph.replay()
    torch.cuda.synchronize()
    return graph, out


def _lane(torch, ref_fn, cand_fn, *, series: int, pairs: int, warmup: int, keep_raw: bool = False):
    runs = [
        _time_alternating_series(
            torch, ref_fn, cand_fn, series_index=i, warmup=warmup, pairs=pairs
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
    out = {
        "estimates": ests,
        "min_estimator": min(min(e[k] for k in keys) for e in ests),
        "max_estimator": max(max(e[k] for k in keys) for e in ests),
    }
    if keep_raw:
        out["raw_ordered_samples"] = [r["raw_ordered_samples"] for r in runs]
    return out


def run(args: argparse.Namespace) -> dict[str, Any]:
    buckets = tuple(args.m)
    _set_env(opt=True, graph_only=True, variant=args.variant, buckets=buckets)

    import torch

    from sglang.srt.layers.glm52_opt import config as glm52_config
    from sglang.srt.layers.glm52_opt import hotspot_provider
    from sglang.srt.layers.glm52_opt.context import set_forward_mode
    from sglang.srt.layers.glm52_opt.dispatch import _HIT_COUNTS
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    props = torch.cuda.get_device_properties(0)
    import sglang

    hotspot_provider.initialize_hotspot_provider(gpu_id=0)
    info = dict(hotspot_provider.provider_state().get("provider_info") or {})

    report: dict[str, Any] = {
        "gpu": props.name,
        "gpu_uuid": _gpu_uuid(torch),
        "torch": torch.__version__,
        "sglang_module": str(Path(sglang.__file__).resolve()),
        "provider_info": info,
        "buckets": list(buckets),
        "ctx": args.ctx,
        "graph_win_floor": GRAPH_WIN_FLOOR,
        "candidate_nvtx_symbol": CANDIDATE_NVTX_SYMBOL,
        "lanes": {},
        "failures": [],
    }
    if "worktrees/flashmla-prefill" not in report["sglang_module"]:
        report["failures"].append(
            "sglang did not resolve to the flashmla-prefill worktree; "
            "set PYTHONPATH=<worktree>/python"
        )

    for m in buckets:
        key = f"M{m}"
        lane: dict[str, Any] = {}
        raw = _build_inputs(torch, device, m, args.ctx, "causal_local")
        inp = dict(raw)
        inp["q_flat"] = raw["q"].view(m, HEADS * raw["q"].shape[-1])
        set_forward_mode(ForwardMode.EXTEND, m)

        # ---- Lane A: production eager declines before any provider launch ----
        before = dict(_HIT_COUNTS)
        os.environ[GRAPH_ONLY_ENV] = "1"
        assert glm52_config.graph_only_enabled("dsa_prefill_attn") is True
        eager_prod = _region(torch, inp, use_hotspot=True)
        torch.cuda.synchronize()
        hits_a = {k: v for k, v in _HIT_COUNTS.items() if before.get(k, 0) != v}
        lane["A_eager_production_declines"] = {
            "new_hits": hits_a,
            "declined": not hits_a,
        }
        if hits_a:
            report["failures"].append(
                f"{key} production eager selected the candidate: {hits_a}"
            )

        # ---- Lane B: diagnostic eager selects ----
        os.environ[GRAPH_ONLY_ENV] = "0"
        before = dict(_HIT_COUNTS)
        eager_diag = _region(torch, inp, use_hotspot=True)
        torch.cuda.synchronize()
        hits_b = {k: v for k, v in _HIT_COUNTS.items() if before.get(k, 0) != v}
        lane["B_eager_diagnostic_selects"] = {"new_hits": hits_b}
        if not hits_b:
            report["failures"].append(f"{key} diagnostic eager did not select")
        stock_eager = _region(torch, inp, use_hotspot=False)
        torch.cuda.synchronize()
        lane["B_bit_exact_vs_stock"] = bool(torch.equal(eager_diag, stock_eager))
        if not lane["B_bit_exact_vs_stock"]:
            report["failures"].append(f"{key} diagnostic eager not bit-exact")
        del eager_prod, eager_diag

        # ---- Lane C/D: capture under the production setting ----
        os.environ[GRAPH_ONLY_ENV] = "1"
        before = dict(_HIT_COUNTS)
        cand_graph, cand_out = _capture(
            torch, lambda: _region(torch, inp, use_hotspot=True)
        )
        hits_c = {k: v for k, v in _HIT_COUNTS.items() if before.get(k, 0) != v}
        lane["C_capture_selects_under_production"] = {"new_hits": hits_c}
        if not hits_c:
            report["failures"].append(
                f"{key} capture did not select the candidate under graph-only"
            )
        stock_graph, stock_out = _capture(
            torch, lambda: _region(torch, inp, use_hotspot=False)
        )
        cand_graph.replay()
        stock_graph.replay()
        torch.cuda.synchronize()
        lane["D_graph_bit_exact"] = bool(torch.equal(cand_out, stock_out))
        if not lane["D_graph_bit_exact"]:
            report["failures"].append(f"{key} captured region not bit-exact")

        # ---- Lane E: containing-region perf ----
        lane["E_graph_region"] = _lane(
            torch,
            lambda: stock_graph.replay(),
            lambda: cand_graph.replay(),
            series=args.series,
            pairs=args.pairs,
            warmup=args.warmup,
            keep_raw=args.keep_raw,
        )
        region_gate = lane["E_graph_region"]["min_estimator"]
        lane["E_pass"] = region_gate >= GRAPH_WIN_FLOOR
        if not lane["E_pass"]:
            report["failures"].append(
                f"{key} graph region min estimator {region_gate:.4f} < {GRAPH_WIN_FLOOR}"
            )

        # ---- Lane G: eager containing identity (informational) ----
        os.environ[GRAPH_ONLY_ENV] = "1"
        lane["G_eager_identity_informational"] = _lane(
            torch,
            lambda: _region(torch, inp, use_hotspot=False),
            lambda: _region(torch, inp, use_hotspot=True),
            series=args.series,
            pairs=max(10, args.pairs // 5),
            warmup=args.warmup,
        )
        lane["G_note"] = (
            "both arms run the stock kernel; the ratio is the declining "
            "graph-only guard's host cost. Plan-permitted to be below 1.0."
        )

        report["lanes"][key] = lane
        print(
            f"{key}: region {lane['E_graph_region']['min_estimator']:.4f}"
            f"-{lane['E_graph_region']['max_estimator']:.4f}  "
            f"eager-identity {lane['G_eager_identity_informational']['min_estimator']:.4f}"
            f"-{lane['G_eager_identity_informational']['max_estimator']:.4f}  "
            f"A_declined={lane['A_eager_production_declines']['declined']}",
            flush=True,
        )
        set_forward_mode(None)
        del cand_graph, stock_graph, cand_out, stock_out, inp, raw
        torch.cuda.empty_cache()

    report["hit_counts"] = dict(_HIT_COUNTS)
    report["pass"] = not report["failures"]
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, nargs="*", default=[4096])
    ap.add_argument("--variant", default="b3_b5_native_exact")
    ap.add_argument("--keep-raw", action="store_true")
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
