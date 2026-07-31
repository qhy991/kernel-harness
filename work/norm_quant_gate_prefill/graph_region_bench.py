"""Paired-interleaved CUDA-graph containing-region benchmark for norm_quant_gate.

WHY THIS EXISTS
---------------
The task harness (`evaluate_task.py`) gates on a CUPTI *span*
(`max(kernel.end) - min(kernel.start)`) of an EAGER call sequence.  For this
region that span is dominated by host-submission gap: the plan's §1.1
measurement puts the eager tax at 66% (M=1024) / 23% (M=4096), and on this
machine a 1.174x eager win on `fused_qkv_a_proj` collapsed to 1.015x under
CUDA-graph replay.  Production runs under CUDA graph, so the promotion gate for
this task is the graph containing-region ratio, measured here.

PROTOCOL (plan §2.3)
--------------------
* Both arms are captured into CUDA graphs that share ONE memory pool and ONE
  set of input tensors, so neither arm gets a private workspace placement the
  other cannot see (kernel-harness prior: "Provider arms must share one
  workspace set").
* Measurement is **paired interleaved**: within one series we alternate
  A,B,A,B,... and form the ratio per index, never quantiles of two independent
  runs.  A second series runs B,A,B,A,... so replay-order bias is visible
  rather than absorbed.
* >= 3 series.  Reported statistic is the WORST of
  {pooled, order-balanced, AB-median, BA-median}.
* Every series resets hidden/residual from pristine copies (outside the timed
  window) so the two arms always see identical numerics, and flushes L2 before
  every single replay so the measurement is cold-L2 like the harness's.
* A same-arm null (stock vs stock) is measured with the identical code path so
  the noise floor and any residual order bias are quantified, not assumed.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import statistics
import sys
from pathlib import Path

import torch

_REPO = Path(__file__).resolve().parents[2]
_HARNESS = _REPO / "testbench" / "harness"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ops = _load("_tb_glm52_ops", _HARNESS / "glm52_ops.py")


# ── arms ────────────────────────────────────────────────────────────────────
def make_stock(inputs):
    """The production sequence, byte-identical to glm52_ops._reference_fusion."""
    return lambda: ops.reference("norm_quant_gate", "prefill", inputs)


def make_candidate(path: str, inputs):
    p = Path(path).expanduser().resolve()
    if p.is_dir():
        p = p / "candidate.py"
    mod = _load(f"_cand_{p.parent.name}_{p.stem}", p)
    return lambda: mod.run(inputs)


# ── graph capture ───────────────────────────────────────────────────────────
def capture(fn, pool, warmup: int = 5):
    """Warm up on a side stream (JIT / autotune / allocator), then capture."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warmup):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, pool=pool):
        fn()
    torch.cuda.synchronize()
    return g


# ── measurement ─────────────────────────────────────────────────────────────
class Flusher:
    """Cold-L2: zero a 2x-L2 buffer before every timed replay (same primitive
    testbench/harness/timing.py uses)."""

    def __init__(self, device):
        n = torch.cuda.get_device_properties(device).L2_cache_size
        self.buf = torch.empty(int(n * 2), dtype=torch.int8, device=device)

    def __call__(self):
        self.buf.zero_()


def _one(graph, flush, ev0, ev1):
    flush()
    ev0.record()
    graph.replay()
    ev1.record()
    ev1.synchronize()
    return ev0.elapsed_time(ev1) * 1e3  # us


def paired_series(gA, gB, flush, reset, n_iter, order):
    """One interleaved series.  Returns per-index (a_us, b_us)."""
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
    reset()
    # untimed settle
    for _ in range(3):
        _one(gA, flush, ev[0], ev[1])
        _one(gB, flush, ev[2], ev[3])
    reset()
    out = []
    for _ in range(n_iter):
        if order == "AB":
            a = _one(gA, flush, ev[0], ev[1])
            b = _one(gB, flush, ev[2], ev[3])
        else:
            b = _one(gB, flush, ev[2], ev[3])
            a = _one(gA, flush, ev[0], ev[1])
        out.append((a, b))
    return out


def _median(xs):
    return statistics.median(xs)


def summarise(series):
    """series: list of (order, [(a,b), ...]).  Ratio = A/B per index."""
    ab = [a / b for o, s in series if o == "AB" for a, b in s]
    ba = [a / b for o, s in series if o == "BA" for a, b in s]
    pooled = _median(ab + ba)
    ab_med = _median(ab) if ab else float("nan")
    ba_med = _median(ba) if ba else float("nan")
    balanced = math.sqrt(ab_med * ba_med) if ab and ba else pooled
    cands = [pooled, balanced] + ([ab_med] if ab else []) + ([ba_med] if ba else [])
    return {
        "pooled": pooled,
        "order_balanced": balanced,
        "ab_median": ab_med,
        "ba_median": ba_med,
        "worst": min(cands),
        "n_ab": len(ab),
        "n_ba": len(ba),
    }


def run_shape(M, cand_path, device, n_series, n_iter, seed=0, S=65536):
    inputs = ops.build_inputs("norm_quant_gate", "prefill", M, S, device, seed)
    h0 = inputs["_hidden0"]
    r0 = inputs["_residual0"]

    def reset():
        inputs["hidden"].copy_(h0)
        inputs["residual"].copy_(r0)
        torch.cuda.synchronize()

    fnA = make_stock(inputs)
    fnB = make_stock(inputs) if cand_path is None else make_candidate(cand_path, inputs)

    pool = torch.cuda.graph_pool_handle()
    reset()
    gA = capture(fnA, pool)
    reset()
    gB = capture(fnB, pool)
    reset()

    flush = Flusher(device)
    series = []
    for i in range(n_series):
        order = "AB" if i % 2 == 0 else "BA"
        series.append((order, paired_series(gA, gB, flush, reset, n_iter, order)))

    stats = summarise(series)
    a_all = [a for _, s in series for a, _ in s]
    b_all = [b for _, s in series for _, b in s]
    return {
        "M": M,
        "stock_us_median": _median(a_all),
        "arm_b_us_median": _median(b_all),
        "stock_us_min": min(a_all),
        "arm_b_us_min": min(b_all),
        "speedup_vs_production": stats,
        "n_series": n_series,
        "n_iter_per_series": n_iter,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", default=None,
                    help="path to candidate .py/dir; omit for the stock-vs-stock null")
    ap.add_argument("--M", type=int, nargs="*", default=[1024, 2048, 4096])
    ap.add_argument("--series", type=int, default=4)
    ap.add_argument("--iters", type=int, default=25)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    props = torch.cuda.get_device_properties(device)

    rows = [run_shape(M, args.candidate, device, args.series, args.iters)
            for M in args.M]
    worst = min(r["speedup_vs_production"]["worst"] for r in rows)
    binding = min(rows, key=lambda r: r["speedup_vs_production"]["worst"])["M"]
    doc = {
        "tag": args.tag,
        "candidate": args.candidate or "STOCK (null control)",
        "gpu": props.name,
        "gpu_uuid": torch.cuda._raw_device_uuid_nvml()[device.index]
        if hasattr(torch.cuda, "_raw_device_uuid_nvml") else None,
        "l2_bytes": props.L2_cache_size,
        "protocol": ("cuda-graph replay, cold-L2 per replay, paired interleaved "
                     "A/B ratio per index, worst of {pooled, order-balanced, "
                     "AB-median, BA-median}"),
        "per_shape": rows,
        "worst_shape_M": binding,
        "worst_speedup_vs_production": worst,
    }
    print(json.dumps(doc, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(doc, indent=2))
    print()
    print(f"{'M':>7} {'stock_us':>10} {'armB_us':>10} {'pooled':>9} {'balanced':>9} "
          f"{'AB':>9} {'BA':>9} {'WORST':>9}")
    for r in rows:
        s = r["speedup_vs_production"]
        print(f"{r['M']:>7} {r['stock_us_median']:>10.2f} {r['arm_b_us_median']:>10.2f} "
              f"{s['pooled']:>8.4f}x {s['order_balanced']:>8.4f}x {s['ab_median']:>8.4f}x "
              f"{s['ba_median']:>8.4f}x {s['worst']:>8.4f}x")


if __name__ == "__main__":
    main()
