"""Paired-interleaved CUDA-graph containing-region A/B measurement.

Gate 3 of the plan requires a graph-replay measurement the harness does not do:
the harness CUPTI metric is ``max(kernel.end) - min(kernel.start)`` — a SPAN —
so every host gap between the three stock kernels is inside its number. Under
CUDA-graph replay those gaps are gone, and on this machine a 1.174x eager win
for ``fused_qkv_a_proj`` collapsed to 1.015x under replay.

Protocol implemented here:

* every arm is captured into its own ``torch.cuda.CUDAGraph``; all arms share
  one workspace set (buffers are allocated once, before any capture) so no arm
  carries a private-placement term the null cannot see;
* replays are **paired and interleaved**, ratio taken per index, in a balanced
  A,B,B,A order so that the "later capture replays slower" bias documented on
  this box cancels;
* the reported speedup is the **worst** of {pooled, order-balanced, AB-median,
  BA-median, worst-series};
* an A/A' **null control** (a second capture of the identical callable) runs in
  the same process and the same interleave, so the noise floor and the
  capture-order bias are measured, not assumed.
"""
from __future__ import annotations

import bisect
import statistics
from dataclasses import dataclass, field
from typing import Callable

import torch


# ── L2 flush ────────────────────────────────────────────────────────────────
class L2Flusher:
    """Cold-L2 between samples, mirroring testbench/harness/timing.py."""

    def __init__(self, device):
        n = int(torch.cuda.get_device_properties(device).L2_cache_size * 2)
        self.buf = torch.empty(n, dtype=torch.int8, device=device)

    def __call__(self):
        self.buf.zero_()


# ── capture ─────────────────────────────────────────────────────────────────
def capture(fn: Callable[[], object], warmup: int = 5) -> torch.cuda.CUDAGraph:
    """Warm on a side stream (so autotune/JIT/alloc happen off-capture), then capture."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warmup):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    return g


# ── timing ──────────────────────────────────────────────────────────────────
def _time_replay(g: torch.cuda.CUDAGraph, flush: "L2Flusher | None",
                 inner: int, reset=None) -> float:
    """Milliseconds per replay, CUDA-event timed on the device timeline.

    With ``flush`` the 252 MB zeroing kernel runs *before* the start event, which
    also keeps the GPU busy while the host submits the remaining three API calls
    — so the start->first-kernel window cannot absorb host submission latency.
    """
    if reset is not None:
        reset()
    if flush is not None:
        flush()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(inner):
        g.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / inner


def _pct(xs, q):
    ys = sorted(xs)
    if len(ys) == 1:
        return ys[0]
    pos = q * (len(ys) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(ys) - 1)
    return ys[lo] + (pos - lo) * (ys[hi] - ys[lo])


@dataclass
class ABResult:
    """a = reference arm, b = candidate arm.  speedup = a / b."""

    name_a: str
    name_b: str
    a_us: list[float] = field(default_factory=list)
    b_us: list[float] = field(default_factory=list)
    order: list[str] = field(default_factory=list)    # 'AB' or 'BA' per pair
    series: list[int] = field(default_factory=list)   # series index per pair

    def _ratios(self, order=None, series=None) -> list[float]:
        return [a / b for a, b, o, s in
                zip(self.a_us, self.b_us, self.order, self.series)
                if (order is None or o == order) and (series is None or s == series)]

    def summary(self) -> dict:
        ab = self._ratios(order="AB")
        ba = self._ratios(order="BA")
        per_pair = self._ratios()
        n_series = max(self.series) + 1
        per_series = [statistics.median(self._ratios(series=s)) for s in range(n_series)]
        pooled = statistics.median(self.a_us) / statistics.median(self.b_us)
        balanced = (statistics.mean([statistics.median(ab), statistics.median(ba)])
                    if ab and ba else None)
        cands = [pooled, statistics.median(per_pair), min(per_series)]
        if ab:
            cands.append(statistics.median(ab))
        if ba:
            cands.append(statistics.median(ba))
        if balanced is not None:
            cands.append(balanced)
        return {
            "arm_a": self.name_a, "arm_b": self.name_b,
            "n_pairs": len(self.a_us), "n_series": n_series,
            "a_us_median": round(statistics.median(self.a_us), 4),
            "b_us_median": round(statistics.median(self.b_us), 4),
            "a_us_p10": round(_pct(self.a_us, 0.10), 4),
            "a_us_p90": round(_pct(self.a_us, 0.90), 4),
            "b_us_p10": round(_pct(self.b_us, 0.10), 4),
            "b_us_p90": round(_pct(self.b_us, 0.90), 4),
            "speedup_pooled": round(pooled, 4),
            "speedup_paired_median": round(statistics.median(per_pair), 4),
            "speedup_AB_median": round(statistics.median(ab), 4) if ab else None,
            "speedup_BA_median": round(statistics.median(ba), 4) if ba else None,
            "speedup_order_balanced": round(balanced, 4) if balanced else None,
            "speedup_per_series": [round(x, 4) for x in per_series],
            "speedup_worst": round(min(cands), 4),
            "spread_a": round(max(self.a_us) / min(self.a_us), 4),
            "spread_b": round(max(self.b_us) / min(self.b_us), 4),
        }


def paired_ab_cupti(ga: torch.cuda.CUDAGraph, gb: torch.cuda.CUDAGraph,
                    name_a: str, name_b: str, *,
                    flush: "L2Flusher | None", series: int = 4, pairs: int = 12,
                    warmup_pairs: int = 4, reset=None) -> ABResult:
    """Same interleave as ``paired_ab``, but the per-sample number is the CUPTI
    device-kernel span ``max(kernel.end) - min(kernel.start)`` — the harness's own
    metric (testbench/harness/timing.py:132) — instead of a CUDA-event delta.

    This matters: the event loop carries ~4.3 us of fixed cost per sample (a
    trivial single-kernel graph measures 6.14 us by event and 1.84 us by CUPTI),
    and that constant lands in BOTH arms, deflating every ratio. CUPTI reads the
    device timeline, so launch and event overhead are excluded while the real
    intra-graph node-transition gaps are kept.
    """
    from cupti import cupti

    launches: list = []
    kernels: list = []

    def buffer_requested():
        return 16 * 1024 * 1024, 0

    def buffer_completed(activities):
        for a in activities:
            if a.kind in (cupti.ActivityKind.CONCURRENT_KERNEL,
                          cupti.ActivityKind.MEMCPY, cupti.ActivityKind.MEMSET):
                kernels.append((a.start, a.end, a.correlation_id))
            elif a.kind in (cupti.ActivityKind.RUNTIME, cupti.ActivityKind.DRIVER):
                launches.append((a.start, a.correlation_id))

    kinds = (cupti.ActivityKind.RUNTIME, cupti.ActivityKind.CONCURRENT_KERNEL,
             cupti.ActivityKind.DRIVER, cupti.ActivityKind.MEMCPY,
             cupti.ActivityKind.MEMSET)

    for _ in range(warmup_pairs):
        if reset:
            reset()
        if flush:
            flush()
        ga.replay()
        if reset:
            reset()
        if flush:
            flush()
        gb.replay()
    torch.cuda.synchronize()

    for k in kinds:
        cupti.activity_enable(k)
    cupti.activity_register_callbacks(buffer_requested, buffer_completed)
    torch.cuda.synchronize()

    windows: list = []          # (arm, series, order, t0, t1)
    idx = 0

    def sample(g, arm, s, order):
        # Restore the mutated inputs BEFORE the flush and BEFORE t0, so the
        # restore is neither timed nor left warm in L2. This mirrors the
        # harness's per-iteration clone_inputs(): without it the in-place
        # residual accumulates across replays and the two arms drift onto
        # different data distributions.
        if reset is not None:
            reset()
        if flush is not None:
            flush()
        t0 = cupti.get_timestamp()
        g.replay()
        t1 = cupti.get_timestamp()
        torch.cuda.synchronize()
        windows.append((arm, s, order, t0, t1))

    for s in range(series):
        for _ in range(pairs):
            order = "AB" if idx % 2 == 0 else "BA"
            if order == "AB":
                sample(ga, "a", s, order)
                sample(gb, "b", s, order)
            else:
                sample(gb, "b", s, order)
                sample(ga, "a", s, order)
            idx += 1

    torch.cuda.synchronize()
    cupti.activity_flush_all(0)
    for k in kinds:
        cupti.activity_disable(k)
    cupti.finalize()

    launches.sort()
    starts = [la[0] for la in launches]
    by_corr: dict = {}
    for st, en, cid in kernels:
        by_corr.setdefault(cid, []).append((st, en))

    res = ABResult(name_a, name_b)
    # walk the windows in emission order so a-samples and b-samples stay
    # index-aligned inside each (series, order) cell — the pairing is the point
    a_iter: dict = {}
    b_iter: dict = {}
    for arm, s, order, t0, t1 in windows:
        lo = bisect.bisect_left(starts, t0)
        hi = bisect.bisect_right(starts, t1)
        cids = {launches[i][1] for i in range(lo, hi)}
        ks = [k for c in cids for k in by_corr.get(c, [])]
        if not ks:
            raise ValueError(f"no kernel activity recorded for a {arm} sample")
        span = (max(e for _, e in ks) - min(st for st, _ in ks)) / 1e3   # us
        (a_iter if arm == "a" else b_iter).setdefault((s, order), []).append(span)
    for (s, order), avals in a_iter.items():
        bvals = b_iter[(s, order)]
        for av, bv in zip(avals, bvals):
            res.a_us.append(av)
            res.b_us.append(bv)
            res.order.append(order)
            res.series.append(s)
    return res


def paired_ab(ga: torch.cuda.CUDAGraph, gb: torch.cuda.CUDAGraph,
              name_a: str, name_b: str, *,
              flush: "L2Flusher | None", series: int = 4, pairs: int = 12,
              inner: int = 1, warmup_pairs: int = 4, reset=None) -> ABResult:
    """Interleaved A/B. Each pair is emitted A,B or B,A, alternating, so the two
    orders are equally represented and any position bias cancels."""
    res = ABResult(name_a, name_b)
    for _ in range(warmup_pairs):
        _time_replay(ga, flush, inner, reset)
        _time_replay(gb, flush, inner, reset)
    idx = 0
    for s in range(series):
        for _ in range(pairs):
            if idx % 2 == 0:
                a = _time_replay(ga, flush, inner, reset)
                b = _time_replay(gb, flush, inner, reset)
                res.order.append("AB")
            else:
                b = _time_replay(gb, flush, inner, reset)
                a = _time_replay(ga, flush, inner, reset)
                res.order.append("BA")
            res.a_us.append(a * 1e3)
            res.b_us.append(b * 1e3)
            res.series.append(s)
            idx += 1
    return res
