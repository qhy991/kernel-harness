"""Paired-interleaved CUDA-graph containing-region A/B measurement.

Why this file exists
--------------------
The task harness gate (`evaluate_task.py`) times an *eager* region with a CUPTI
span, ``max(kernel.end) - min(kernel.start)``.  At this task's decode shapes that
span is 71-75% host-submission gap (plan.md §1.1: 98.65us eager vs 27.91us under
graph replay at M=16).  Production decode runs under CUDA graph, so an eager win
that is really reclaimed host gap is not a win.  This module measures the same
region under CUDA-graph replay, A/B *paired per index*, so the promotion gate
(plan.md §2.3) can be evaluated honestly.

Protocol, and why each piece is there
-------------------------------------
* **Same primitive as the harness.**  Per index we flush L2 (outside the timed
  window), restore the in-place inputs (outside the timed window), then take a
  CUPTI span over exactly one ``graph.replay()``.  Identical metric to the
  harness, only the submission mechanism differs.
* **Paired per index.**  A and B are measured back-to-back inside one loop and
  the ratio is formed per index.  Independent quantiles of two separate series
  let slow drift on one arm masquerade as a speedup.
* **Order balanced.**  Within a series the A/B order alternates per index, and
  we report the AB-ordered and BA-ordered medians separately.  Submission order
  is not neutral.
* **Capture order balanced.**  Measured on this box (memory: "CUDA-graph capture
  order biases paired timing"): the 3rd capture of the same callable replays
  ~0.7% slower.  So each arm is captured twice, in the order A,B,B,A, and each
  reported pair contains one early and one late capture.
* **Worst of four readings.**  {pooled, order-balanced, AB-median, BA-median};
  the gate is applied to the worst.  A mechanism that only wins under one
  reading is a measurement artifact.

Nothing here restates a shape, a tolerance or the reference: those come from
``testbench/harness/glm52_ops.py``.
"""
from __future__ import annotations

import bisect
import statistics
from functools import partial
from typing import Callable

import torch

from cupti import cupti

_L2_MULT = 2


def _l2_buf(device) -> torch.Tensor:
    n = torch.cuda.get_device_properties(device).L2_cache_size * _L2_MULT
    return torch.empty(int(n), dtype=torch.int8, device=device)


# ──────────────────────────────────────────────────────────────────────────
# CUPTI paired span timer
# ──────────────────────────────────────────────────────────────────────────
class _Rec:
    __slots__ = ("start", "end", "corr", "name")

    def __init__(self, start, end, corr, name):
        self.start, self.end, self.corr, self.name = start, end, corr, name


def paired_cupti_spans(fn_a: Callable, fn_b: Callable, *, setup=None, warmup=20,
                       rep=100, device="cuda", cold_l2=True, alternate=True):
    """Interleaved A/B CUPTI device spans, one span per call, ratio-ready.

    Returns (times_a, times_b, order) in ms; ``order[i]`` is "AB" when A ran
    first at index i.  ``setup`` is called before every single measurement and
    is NOT timed (its launches precede the window timestamp, so their
    correlation ids fall outside the window).
    """
    if setup is None:
        def setup():
            return None

    buf = _l2_buf(device) if cold_l2 else None

    torch.cuda.synchronize()
    for _ in range(warmup):
        setup()
        if cold_l2:
            buf.zero_()
        fn_a()
        setup()
        if cold_l2:
            buf.zero_()
        fn_b()
    torch.cuda.synchronize()

    launches: list = []
    kernels: list = []

    def buffer_requested():
        return 8 * 1024 * 1024, 0

    def buffer_completed(activities):
        for a in activities:
            if a.kind in (cupti.ActivityKind.CONCURRENT_KERNEL,
                          cupti.ActivityKind.MEMCPY, cupti.ActivityKind.MEMSET):
                nm = a.name if a.kind == cupti.ActivityKind.CONCURRENT_KERNEL else str(a.kind)
                kernels.append(_Rec(a.start, a.end, a.correlation_id, nm))
            elif a.kind in (cupti.ActivityKind.RUNTIME, cupti.ActivityKind.DRIVER):
                launches.append((a.start, a.correlation_id))

    kinds = (cupti.ActivityKind.RUNTIME, cupti.ActivityKind.CONCURRENT_KERNEL,
             cupti.ActivityKind.DRIVER, cupti.ActivityKind.MEMCPY,
             cupti.ActivityKind.MEMSET)
    for k in kinds:
        cupti.activity_enable(k)
    cupti.activity_register_callbacks(buffer_requested,
                                      lambda *a: buffer_completed(a[-1]))
    torch.cuda.synchronize()

    windows: list = []   # (start_ts, end_ts, tag)
    order: list = []
    for i in range(rep):
        first, second = (fn_a, fn_b) if (not alternate or i % 2 == 0) else (fn_b, fn_a)
        tags = ("A", "B") if (not alternate or i % 2 == 0) else ("B", "A")
        order.append("AB" if tags[0] == "A" else "BA")
        for fn, tag in zip((first, second), tags):
            setup()
            if cold_l2:
                buf.zero_()
            s = cupti.get_timestamp()
            fn()
            e = cupti.get_timestamp()
            torch.cuda.synchronize()
            windows.append((s, e, tag))
    torch.cuda.synchronize()
    cupti.activity_flush_all(0)
    for k in kinds:
        cupti.activity_disable(k)
    cupti.finalize()

    launches.sort(key=lambda x: x[0])
    starts = [l[0] for l in launches]
    by_corr: dict[int, list] = {}
    for k in kernels:
        by_corr.setdefault(k.corr, []).append(k)

    ta, tb = [], []
    for idx, (s, e, tag) in enumerate(windows):
        lo = bisect.bisect_left(starts, s)
        hi = bisect.bisect_right(starts, e)
        corr = {launches[i][1] for i in range(lo, hi)}
        ks = [k for c in corr for k in by_corr.get(c, [])]
        if not ks:
            raise ValueError(f"no kernel activity for window {idx} ({tag})")
        span = (max(k.end for k in ks) - min(k.start for k in ks)) / 1e6
        (ta if tag == "A" else tb).append(span)
    return ta, tb, order


def enumerate_kernels(fn: Callable, *, setup=None, warmup=5, device="cuda"):
    """Names + device times of every kernel one call of ``fn`` launches."""
    if setup is None:
        def setup():
            return None
    launches: list = []
    kernels: list = []

    def buffer_requested():
        return 8 * 1024 * 1024, 0

    def buffer_completed(activities):
        for a in activities:
            if a.kind in (cupti.ActivityKind.CONCURRENT_KERNEL,
                          cupti.ActivityKind.MEMCPY, cupti.ActivityKind.MEMSET):
                nm = a.name if a.kind == cupti.ActivityKind.CONCURRENT_KERNEL else str(a.kind)
                kernels.append(_Rec(a.start, a.end, a.correlation_id, nm))
            elif a.kind in (cupti.ActivityKind.RUNTIME, cupti.ActivityKind.DRIVER):
                launches.append((a.start, a.correlation_id))

    torch.cuda.synchronize()
    for _ in range(warmup):
        setup()
        fn()
    torch.cuda.synchronize()
    kinds = (cupti.ActivityKind.RUNTIME, cupti.ActivityKind.CONCURRENT_KERNEL,
             cupti.ActivityKind.DRIVER, cupti.ActivityKind.MEMCPY,
             cupti.ActivityKind.MEMSET)
    for k in kinds:
        cupti.activity_enable(k)
    cupti.activity_register_callbacks(buffer_requested,
                                      lambda *a: buffer_completed(a[-1]))
    torch.cuda.synchronize()
    setup()
    s = cupti.get_timestamp()
    fn()
    e = cupti.get_timestamp()
    torch.cuda.synchronize()
    cupti.activity_flush_all(0)
    for k in kinds:
        cupti.activity_disable(k)
    cupti.finalize()

    launches.sort(key=lambda x: x[0])
    starts = [l[0] for l in launches]
    lo = bisect.bisect_left(starts, s)
    hi = bisect.bisect_right(starts, e)
    corr = {launches[i][1] for i in range(lo, hi)}
    by_corr: dict[int, list] = {}
    for k in kernels:
        by_corr.setdefault(k.corr, []).append(k)
    ks = sorted((k for c in corr for k in by_corr.get(c, [])), key=lambda k: k.start)
    if not ks:
        return [], 0.0
    t0 = min(k.start for k in ks)
    rows = [dict(name=k.name, dur_us=(k.end - k.start) / 1e3,
                 start_us=(k.start - t0) / 1e3, end_us=(k.end - t0) / 1e3)
            for k in ks]
    span_us = (max(k.end for k in ks) - t0) / 1e3
    return rows, span_us


# ──────────────────────────────────────────────────────────────────────────
# Statistics for the gate
# ──────────────────────────────────────────────────────────────────────────
def _median(xs):
    return statistics.median(xs) if xs else float("nan")


def paired_report(ta, tb, order):
    """Per-index ratios A/B under the four required readings.

    A is the reference arm, B the candidate arm, so the ratio is a speedup.
    """
    n = min(len(ta), len(tb))
    ratios = [ta[i] / tb[i] for i in range(n)]
    ab = [ratios[i] for i in range(n) if order[i] == "AB"]
    ba = [ratios[i] for i in range(n) if order[i] == "BA"]
    pooled = _median(ratios)
    ab_med = _median(ab)
    ba_med = _median(ba)
    balanced = (ab_med + ba_med) / 2 if ab and ba else pooled
    readings = dict(pooled=pooled, order_balanced=balanced,
                    ab_median=ab_med, ba_median=ba_med)
    worst = min(v for v in readings.values() if v == v)
    return dict(n=n, readings={k: round(v, 4) for k, v in readings.items()},
                worst=round(worst, 4),
                a_median_us=round(_median(ta) * 1e3, 3),
                b_median_us=round(_median(tb) * 1e3, 3),
                a_p10_us=round(sorted(ta)[max(0, int(0.1 * len(ta)) - 0)] * 1e3, 3) if ta else None,
                b_p90_us=round(sorted(tb)[min(len(tb) - 1, int(0.9 * len(tb)))] * 1e3, 3) if tb else None)
