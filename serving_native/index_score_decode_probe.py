"""Fair-measurement + hypothesis probe for the decode index-score leaf.

Two questions decide whether *any* bounded identity can reach the leaf ratio
the containing region needs:

A. **How much of the measured leaf lane is graph-replay overhead?**
   Capture ``K`` back-to-back score calls in one graph and fit
   ``ms(K) = replay_overhead + K * kernel_cost``.  A single-node graph is
   ~3 us of pure replay on B200, which dilutes any real kernel ratio; the
   contract must be read against the slope, not the intercept.

B. **Is the leaf cost set by the scheduler's per-SM work quantum?**
   ``sm100_paged_mqa_logits_metadata`` splits ``sum_r ceil(ctx_r/SPLIT_KV)``
   work units evenly over ``num_sms`` SMs, so the kernel's critical path is the
   *maximum* units on any SM, ``ceil(units / num_sms)``.  At the locked context
   of 8192 and ``SPLIT_KV = 256`` each request contributes 32 units, so

       M16 -> 512 units / 148 SMs -> max 4 vs mean 3.46  (15.6% tail)
       M32 -> 1024 units / 148 SMs -> max 7 vs mean 6.92  ( 1.2% tail)

   If measured time tracks ``max_units`` (a staircase in M) rather than M
   itself, the M16 tail is real headroom and a finer split can claim it; if it
   tracks M smoothly, the tail theory is wrong and that lever is dead.

Stock only.  No candidate is built or timed here.
"""

from __future__ import annotations

import argparse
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

from serving_native.index_score_decode_fixture import (  # noqa: E402
    CONTEXT,
    PAGE_SIZE,
    PAGES_PER_SEQUENCE,
    build_inputs,
    stock_score,
)

SPLIT_KV = 256
UNITS_PER_REQUEST = CONTEXT // SPLIT_KV  # 32


def _predicted_max_units(m: int, sm_count: int) -> int:
    """Peak per-SM work units the metadata kernel can assign."""
    total = m * UNITS_PER_REQUEST
    base, rem = divmod(total, sm_count)
    return base + (1 if rem else 0)


def capture_repeated(torch, fn: Callable[[], Any], k: int) -> Callable[[], None]:
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            for _ in range(k):
                fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(k):
            fn()
    torch.cuda.synchronize()

    def replay() -> None:
        graph.replay()

    replay._graph = graph
    return replay


def timed_ms(torch, replay, *, warmup: int, iters: int, repeats: int) -> float:
    for _ in range(warmup):
        replay()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            replay()
        end.record()
        end.synchronize()
        samples.append(float(start.elapsed_time(end)) / iters)
    return statistics.median(samples)


def _fit(xs: list[int], ys: list[float]) -> tuple[float, float]:
    """Ordinary least squares ``y = intercept + slope * x``."""
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    return my - slope * mx, slope


def probe_overhead(torch, device, m: int, sm_count: int, ks: list[int]) -> dict[str, Any]:
    inp = build_inputs(torch, device, m, sm_count=sm_count)
    points = []
    for k in ks:
        replay = capture_repeated(torch, lambda: stock_score(inp), k)
        ms = timed_ms(torch, replay, warmup=20, iters=max(1, 400 // k), repeats=5)
        points.append({"k": k, "graph_ms": ms, "per_call_us": ms * 1e3 / k})
    intercept, slope = _fit([p["k"] for p in points], [p["graph_ms"] for p in points])
    return {
        "m": m,
        "points": points,
        "replay_overhead_us": intercept * 1e3,
        "kernel_cost_us": slope * 1e3,
        "single_node_dilution": (intercept + slope) / slope,
    }


def probe_staircase(
    torch, device, sm_count: int, ms_values: list[int], k: int
) -> list[dict[str, Any]]:
    rows = []
    for m in ms_values:
        # build_inputs locks M to the decode buckets; the staircase probe is a
        # diagnostic over the same fixture geometry, so build it directly.
        inp = _build_any_m(torch, device, m, sm_count)
        replay = capture_repeated(torch, lambda: stock_score(inp), k)
        ms = timed_ms(torch, replay, warmup=20, iters=max(1, 400 // k), repeats=5)
        per_call_us = ms * 1e3 / k
        max_units = _predicted_max_units(m, sm_count)
        rows.append(
            {
                "m": m,
                "per_call_us": per_call_us,
                "total_units": m * UNITS_PER_REQUEST,
                "max_units_per_sm": max_units,
                "mean_units_per_sm": m * UNITS_PER_REQUEST / sm_count,
                "us_per_max_unit": per_call_us / max_units,
            }
        )
        del inp, replay
        torch.cuda.empty_cache()
    return rows


def _build_any_m(torch, device, m: int, sm_count: int, context: int | None = None):
    """Same fixture geometry, unlocked M/context (diagnostic sweeps only)."""
    return build_inputs(
        torch, device, m, sm_count=sm_count, context=context, allow_unlocked=True
    )


def probe_context(
    torch, device, sm_count: int, m: int, contexts: list[int], k: int
) -> list[dict[str, Any]]:
    """Shrink the body, keep the launch: isolate the kernel's fixed cost.

    Every context uses the identical launch geometry (148 CTAs x 384 threads,
    the same ~215 KiB of dynamic shared memory, the same TMEM allocation, the
    same five TMA descriptor prefetches and the same PDL grid dependency).
    Only the amount of KV a CTA streams changes.  Extrapolating to zero work
    therefore measures the prologue + launch floor of *this* kernel shape,
    which is the part no bounded PTX/SASS identity inside the pipeline body can
    remove.
    """
    rows = []
    for context in contexts:
        inp = _build_any_m(torch, device, m, sm_count, context=context)
        replay = capture_repeated(torch, lambda: stock_score(inp), k)
        ms = timed_ms(torch, replay, warmup=20, iters=max(1, 400 // k), repeats=5)
        units = m * math.ceil(context / SPLIT_KV)
        rows.append(
            {
                "m": m,
                "context": context,
                "per_call_us": ms * 1e3 / k,
                "total_units": units,
                "max_units_per_sm": (units + sm_count - 1) // sm_count,
                "kv_bytes_mib": m * context * 132 / (1 << 20),
            }
        )
        del inp, replay
        torch.cuda.empty_cache()
    return rows


def run(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("probe requires a leased CUDA device")
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    props = torch.cuda.get_device_properties(0)
    sm_count = props.multi_processor_count

    evidence: dict[str, Any] = {
        "contract": "glm52-index-score-decode-probe-v1",
        "gpu": {
            "name": props.name,
            "uuid": os.environ.get("GLM52_PHYSICAL_GPU_UUID", "unknown"),
            "sm_count": sm_count,
        },
        "split_kv": SPLIT_KV,
        "units_per_request": UNITS_PER_REQUEST,
        "overhead_fits": [
            probe_overhead(torch, device, m, sm_count, args.ks) for m in (16, 32)
        ],
        "staircase": probe_staircase(torch, device, sm_count, args.staircase, args.k),
        "context_sweep": {
            str(m): probe_context(torch, device, sm_count, m, args.contexts, args.k)
            for m in (16, 32)
        },
    }
    return evidence


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ks", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--k", type=int, default=16)
    parser.add_argument(
        "--staircase",
        type=int,
        nargs="+",
        default=[5, 9, 10, 14, 15, 16, 19, 20, 24, 28, 32, 33],
    )
    parser.add_argument(
        "--contexts", type=int, nargs="+",
        default=[64, 256, 512, 1024, 2048, 4096, 8192],
    )
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    evidence = run(args)
    text = json.dumps(evidence, indent=2, sort_keys=True)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text + "\n")

    print("== replay-overhead fit (graph_ms = c + K * kernel) ==")
    for fit in evidence["overhead_fits"]:
        print(
            f"  M{fit['m']:>3}  replay_overhead={fit['replay_overhead_us']:6.3f}us"
            f"  kernel={fit['kernel_cost_us']:6.3f}us"
            f"  1-node dilution={fit['single_node_dilution']:.2f}x"
        )
        for p in fit["points"]:
            print(f"        K={p['k']:>3}  graph={p['graph_ms'] * 1e3:8.3f}us"
                  f"  per_call={p['per_call_us']:7.3f}us")
    print("== max-units staircase ==")
    print("   M   per_call_us  total_units  max/SM  mean/SM   us_per_max_unit")
    for row in evidence["staircase"]:
        print(
            f"  {row['m']:>3}  {row['per_call_us']:10.3f}  {row['total_units']:>11}"
            f"  {row['max_units_per_sm']:>6}  {row['mean_units_per_sm']:7.2f}"
            f"  {row['us_per_max_unit']:15.4f}"
        )
    print("== context sweep (same launch geometry, shrinking body) ==")
    for m, rows in evidence["context_sweep"].items():
        base = rows[0]
        print(f"  M{m}:")
        for row in rows:
            print(
                f"    ctx={row['context']:>6}  per_call={row['per_call_us']:7.3f}us"
                f"  units={row['total_units']:>5}  max/SM={row['max_units_per_sm']:>3}"
                f"  kv={row['kv_bytes_mib']:7.2f}MiB"
                f"  body_over_floor={row['per_call_us'] - base['per_call_us']:7.3f}us"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
