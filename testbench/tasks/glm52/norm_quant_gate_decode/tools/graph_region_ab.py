#!/usr/bin/env python
"""Paired-interleaved CUDA-graph containing-region A/B for norm_quant_gate.

This is the PROMOTION GATE for this task. The harness's own eager gate is
dominated by host-submission gap (measured on this box: the stock region's eager
CUPTI span is ~107 us against a ~33 us graph replay), and production decode runs
under CUDA graph. So the number that decides anything is measured here.

Protocol (ported from the serving_native v2 contract runner, which is the
campaign's established method):

  * 4 graphs per series captured in the balanced order  R, C, C, R.
    Reference owns {R-first, R-after-C}; candidate owns {C-after-R, C-first}.
    Each side is therefore captured once before and once after the other side,
    so capture-order warmth cannot favour either arm.  (MEMORY: the 3rd capture
    of the same callable replays ~0.7% slower — order balance is not optional.)
  * The region is captured ONCE per graph, matching one decoder layer step.
  * Events are recorded on the capture's own private side stream.
  * Input restore (hidden/residual are updated in place) and the L2 flush happen
    BEFORE start.record, i.e. outside the timed window.
  * Order alternates every pair, and each series' starting order flips, giving
    two independent order-balancing axes.
  * Four estimators, reported as the WORST:
        pooled          = median(ref latencies) / median(cand latencies)
        ab_median       = median(ratio) over pairs run reference-first
        ba_median       = median(ratio) over pairs run candidate-first
        order_balanced  = sqrt(ab_median * ba_median)
    All four must clear the gate, in EVERY series.

Every raw sample is persisted so the estimators can be re-derived offline.
"""
from __future__ import annotations

import ctypes
import json
import math
import statistics
from dataclasses import dataclass, field
from typing import Callable

import torch

GATE = 1.15          # plan.md §2.3 graph containing-region gate
MIN_SERIES = 3


# ── CUDA-graph node introspection (driver API) ──────────────────────────────
_CU = None


def _cu():
    global _CU
    if _CU is None:
        _CU = ctypes.CDLL("libcuda.so.1")
    return _CU


_NODE_TYPE = {0: "KERNEL", 1: "MEMCPY", 2: "MEMSET", 3: "HOST", 4: "GRAPH",
              5: "EMPTY", 6: "WAIT_EVENT", 7: "EVENT_RECORD",
              8: "EXT_SEMAS_SIGNAL", 9: "EXT_SEMAS_WAIT", 10: "MEM_ALLOC",
              11: "MEM_FREE", 12: "BATCH_MEM_OP", 13: "CONDITIONAL"}


def inspect_graph(g) -> dict:
    """node count + per-node type/kernel-name/geometry, straight from the driver.

    Gate 5 of the plan: prove the binary you timed is the one you claim.
    Configuration names and source comments are not proof; this is.

    Every driver handle is passed as an explicit c_void_p — ctypes defaults an
    untyped int argument to c_int and silently truncates a 64-bit CUgraphNode,
    which segfaults inside cuGraphNodeGetType.
    """
    try:
        raw = g.raw_cuda_graph()
    except Exception as exc:
        return {"error": f"raw_cuda_graph unavailable: {type(exc).__name__}: {exc}"}
    cu = _cu()
    cu.cuGraphGetNodes.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                   ctypes.POINTER(ctypes.c_size_t)]
    cu.cuGraphGetNodes.restype = ctypes.c_int
    cu.cuGraphNodeGetType.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
    cu.cuGraphNodeGetType.restype = ctypes.c_int
    n = ctypes.c_size_t(0)
    rc = cu.cuGraphGetNodes(ctypes.c_void_p(raw), None, ctypes.byref(n))
    if rc != 0:
        return {"error": f"cuGraphGetNodes rc={rc}"}
    cnt = n.value
    arr = (ctypes.c_void_p * cnt)()
    rc = cu.cuGraphGetNodes(ctypes.c_void_p(raw), ctypes.cast(arr, ctypes.c_void_p),
                            ctypes.byref(n))
    if rc != 0:
        return {"error": f"cuGraphGetNodes(2) rc={rc}"}

    class KernelNodeParams(ctypes.Structure):
        _fields_ = [("func", ctypes.c_void_p),
                    ("gridDimX", ctypes.c_uint), ("gridDimY", ctypes.c_uint),
                    ("gridDimZ", ctypes.c_uint),
                    ("blockDimX", ctypes.c_uint), ("blockDimY", ctypes.c_uint),
                    ("blockDimZ", ctypes.c_uint),
                    ("sharedMemBytes", ctypes.c_uint),
                    ("kernelParams", ctypes.c_void_p),
                    ("extra", ctypes.c_void_p),
                    ("kern", ctypes.c_void_p), ("ctx", ctypes.c_void_p),
                    ("clusterDimX", ctypes.c_uint), ("clusterDimY", ctypes.c_uint),
                    ("clusterDimZ", ctypes.c_uint),
                    ("clusterSchedulingPolicyPreference", ctypes.c_uint)]

    try:
        cu.cuGraphKernelNodeGetParams_v2.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(KernelNodeParams)]
        cu.cuGraphKernelNodeGetParams_v2.restype = ctypes.c_int
        cu.cuFuncGetName.argtypes = [ctypes.POINTER(ctypes.c_char_p), ctypes.c_void_p]
        cu.cuFuncGetName.restype = ctypes.c_int
        have_params = True
    except AttributeError:
        have_params = False

    nodes = []
    for i in range(cnt):
        h = ctypes.c_void_p(arr[i])
        t = ctypes.c_int(-1)
        rec = {}
        if cu.cuGraphNodeGetType(h, ctypes.byref(t)) == 0:
            rec["type"] = _NODE_TYPE.get(t.value, str(t.value))
        else:
            rec["type"] = "?"
        if rec["type"] == "KERNEL" and have_params:
            p = KernelNodeParams()
            if cu.cuGraphKernelNodeGetParams_v2(h, ctypes.byref(p)) == 0:
                name = ctypes.c_char_p()
                fn_handle = p.kern if p.kern else p.func
                if fn_handle and cu.cuFuncGetName(
                        ctypes.byref(name), ctypes.c_void_p(fn_handle)) == 0 and name.value:
                    rec["kernel"] = name.value.decode(errors="replace")
                rec["grid"] = [p.gridDimX, p.gridDimY, p.gridDimZ]
                rec["block"] = [p.blockDimX, p.blockDimY, p.blockDimZ]
                rec["smem"] = p.sharedMemBytes
                rec["cluster"] = [p.clusterDimX, p.clusterDimY, p.clusterDimZ]
        nodes.append(rec)
    return {"node_count": cnt, "nodes": nodes}


# ── capture / replay ────────────────────────────────────────────────────────
@dataclass
class Replica:
    label: str
    graph: torch.cuda.CUDAGraph
    stream: torch.cuda.Stream
    capture_tag: str
    info: dict = field(default_factory=dict)


def capture(fn, restore, tag, label, warm=3, pool=None) -> Replica:
    """Capture one graph.

    `pool` MUST be shared across all four captures of a series. Without it every
    graph gets its own private memory pool, so the tensors the region allocates
    internally (the quant wrapper's x_fp8/x_scale) land at different addresses in
    each arm — and that placement term alone moved the stock-vs-stock null lane
    by up to 6.0% on this box, which is larger than any margin worth reporting.
    (MEMORY: provider arms must share one workspace set.)
    """
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warm):
            restore()
            fn()
    s.synchronize()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    try:
        g = torch.cuda.CUDAGraph(keep_graph=True)
    except TypeError:
        g = torch.cuda.CUDAGraph()
    restore()
    kw = {"stream": s}
    if pool is not None:
        kw["pool"] = pool
    with torch.cuda.graph(g, **kw):
        fn()
    torch.cuda.synchronize()
    return Replica(label=label, graph=g, stream=s, capture_tag=tag,
                   info=inspect_graph(g))


class Pool:
    """Round-robin over the replicas an arm owns (captured before/after the other)."""

    def __init__(self, replicas):
        self.r = list(replicas)
        self.i = 0

    def next(self):
        x = self.r[self.i % len(self.r)]
        self.i += 1
        return x

    def reset(self):
        self.i = 0


def time_one(rep: Replica, restore, l2buf) -> float:
    """One timed replay, in microseconds, via CUDA events.

    WARNING: on this box cuda-event elapsed_time quantizes to ~1.024 us — every
    sample lands on a multiple of 1024 ns, so a 30 us region is resolved to ~3%.
    That is enough for the ceiling (1.22x) but NOT to separate 1.14x from the
    1.15x gate. Use the CUPTI backend (time_series_cupti) for anything the
    verdict depends on; this stays as a cross-check.
    """
    cur = torch.cuda.current_stream()
    rep.stream.wait_stream(cur)
    with torch.cuda.stream(rep.stream):
        restore()
        if l2buf is not None:
            l2buf.zero_()
        st = torch.cuda.Event(enable_timing=True)
        en = torch.cuda.Event(enable_timing=True)
        st.record(rep.stream)
        rep.graph.replay()
        en.record(rep.stream)
    en.synchronize()
    cur.wait_stream(rep.stream)
    return st.elapsed_time(en) * 1e3


# ── CUPTI backend: ns-resolution device span per replay ─────────────────────
try:
    from cupti import cupti as _cupti
    HAVE_CUPTI = True
except Exception:
    HAVE_CUPTI = False

_CUPTI_KINDS = None


def _kinds():
    global _CUPTI_KINDS
    if _CUPTI_KINDS is None:
        _CUPTI_KINDS = (_cupti.ActivityKind.CONCURRENT_KERNEL,
                        _cupti.ActivityKind.MEMCPY,
                        _cupti.ActivityKind.MEMSET)
    return _CUPTI_KINDS


def time_series_cupti(order: list, restore, l2buf) -> list[float]:
    """Execute an ordered list of replicas and return each one's device span (us).

    Same metric the harness uses (max(kernel.end) - min(kernel.start)), but per
    graph replay instead of per eager call. Attribution is by wall-clock window:
    every sample is bracketed by cupti.get_timestamp() and followed by a device
    sync, so a kernel belongs to exactly one sample.
    """
    kernels: list = []

    def buffer_requested():
        return 16 * 1024 * 1024, 0

    def buffer_completed(activities):
        for a in activities:
            if a.kind in _kinds():
                kernels.append((a.start, a.end))

    torch.cuda.synchronize()
    for k in _kinds():
        _cupti.activity_enable(k)
    _cupti.activity_register_callbacks(buffer_requested, buffer_completed)
    torch.cuda.synchronize()

    windows = []
    for rep in order:
        cur = torch.cuda.current_stream()
        rep.stream.wait_stream(cur)
        with torch.cuda.stream(rep.stream):
            restore()
            if l2buf is not None:
                l2buf.zero_()
        rep.stream.synchronize()
        s = _cupti.get_timestamp()
        with torch.cuda.stream(rep.stream):
            rep.graph.replay()
        rep.stream.synchronize()
        e = _cupti.get_timestamp()
        torch.cuda.current_stream().wait_stream(rep.stream)
        windows.append((s, e))

    torch.cuda.synchronize()
    _cupti.activity_flush_all(0)
    for k in _kinds():
        _cupti.activity_disable(k)
    _cupti.finalize()

    kernels.sort()
    # Attribute by kernel START inside the window. Requiring the END to also fall
    # inside drops the last kernel of a replay whenever its completion is
    # timestamped after the host-side get_timestamp(), which happens for the
    # gemm-only arm and empties the window entirely.
    out = []
    missing = 0
    for (s, e) in windows:
        sel = [k for k in kernels if s <= k[0] <= e]
        if not sel:
            missing += 1
            out.append(float("nan"))
            continue
        out.append((max(k[1] for k in sel) - min(k[0] for k in sel)) / 1e3)
    if missing:
        good = [v for v in out if v == v]
        if not good or missing > 0.05 * len(windows):
            raise ValueError(
                f"CUPTI attribution failed for {missing}/{len(windows)} replays")
        med = statistics.median(good)
        out = [med if v != v else v for v in out]
    return out


# ── estimators ──────────────────────────────────────────────────────────────
def _median(xs):
    return statistics.median(xs)


def estimators(samples: list[dict]) -> dict:
    ref = [s["us"] for s in samples if s["arm"] == "A"]
    cand = [s["us"] for s in samples if s["arm"] == "B"]
    pairs = {}
    for s in samples:
        pairs.setdefault(s["pair"], {})[s["arm"]] = s
    ab, ba = [], []
    for pi, d in sorted(pairs.items()):
        if "A" not in d or "B" not in d:
            continue
        ratio = d["A"]["us"] / d["B"]["us"]
        (ab if d["A"]["order"] == "AB" else ba).append(ratio)
    pooled = _median(ref) / _median(cand)
    ab_m = _median(ab) if ab else float("nan")
    ba_m = _median(ba) if ba else float("nan")
    ob = math.sqrt(ab_m * ba_m) if ab and ba else float("nan")
    est = {"pooled": pooled, "ab_median": ab_m, "ba_median": ba_m,
           "order_balanced": ob}
    est["worst"] = min(v for v in est.values() if not math.isnan(v))
    est["ref_median_us"] = _median(ref)
    est["cand_median_us"] = _median(cand)
    est["n_pairs"] = len(ab) + len(ba)
    return est


def run_ab(ref_fn, cand_fn, restore, *, series=MIN_SERIES, pairs=30,
           warmup_pairs=5, cold_l2=True, device=None, tag="ab",
           timer="cupti") -> dict:
    """The full protocol. Returns per-series estimators + raw ordered samples."""
    device = device or torch.device("cuda:0")
    l2buf = None
    if cold_l2:
        n = torch.cuda.get_device_properties(device).L2_cache_size * 2
        l2buf = torch.empty(n, dtype=torch.int8, device=device)

    out = {"tag": tag, "gate": GATE, "series": [], "raw": [],
           "protocol": "graph_paired_interleaved_RCCR_4estimator_v1",
           "cold_l2": cold_l2, "pairs_per_series": pairs,
           "warmup_pairs": warmup_pairs,
           "timer": timer if (timer != "cupti" or HAVE_CUPTI) else "event-NO-CUPTI"}

    if timer == "cupti" and not HAVE_CUPTI:
        timer = "event"
    for si in range(series):
        plan = [("A", ref_fn, "R-first"), ("B", cand_fn, "C-after-R"),
                ("B", cand_fn, "C-first"), ("A", ref_fn, "R-after-C")]
        pool = torch.cuda.graph_pool_handle()
        reps = [capture(fn, restore, ctag, arm, pool=pool)
                for arm, fn, ctag in plan]
        if si == 0:
            out["graph_info"] = {r.capture_tag: r.info for r in reps}
            ids = [id(r.graph) for r in reps]
            out["distinct_graphs"] = len(set(ids)) == 4
        pool = {"A": Pool([reps[0], reps[3]]), "B": Pool([reps[1], reps[2]])}

        start_order = "AB" if si % 2 == 0 else "BA"
        for wi in range(warmup_pairs):
            order = start_order if wi % 2 == 0 else ("BA" if start_order == "AB" else "AB")
            for arm in order:
                time_one(pool[arm].next(), restore, l2buf)
        pool["A"].reset()
        pool["B"].reset()

        # Build the whole ordered plan first, then execute it under ONE timing
        # session, so the two arms are interleaved sample-by-sample.
        plan_samples = []
        for pi in range(pairs):
            order = start_order if pi % 2 == 0 else ("BA" if start_order == "AB" else "AB")
            for pos, arm in enumerate(order):
                plan_samples.append({"series": si, "pair": pi, "position": pos,
                                     "order": order, "arm": arm,
                                     "rep": pool[arm].next()})
        if timer == "cupti":
            us_list = time_series_cupti([s["rep"] for s in plan_samples],
                                        restore, l2buf)
        else:
            us_list = [time_one(s["rep"], restore, l2buf) for s in plan_samples]
        samples = []
        for s, us in zip(plan_samples, us_list):
            samples.append({k: s[k] for k in
                            ("series", "pair", "position", "order", "arm")}
                           | {"us": us, "capture": s["rep"].capture_tag})
        est = estimators(samples)
        est["series"] = si
        est["start_order"] = start_order
        out["series"].append(est)
        out["raw"].extend(samples)
        for r in reps:
            del r.graph
        del reps, pool
        torch.cuda.synchronize()

    worsts = [s["worst"] for s in out["series"]]
    out["worst_over_series"] = min(worsts)
    out["median_over_series"] = _median([s["pooled"] for s in out["series"]])
    out["all_series_pass"] = all(w >= GATE for w in worsts)
    return out


def summarize(res: dict) -> str:
    L = [f"[{res['tag']}]  worst-of-4 over {len(res['series'])} series: "
         f"{res['worst_over_series']:.4f}x   (gate {res['gate']:.2f}x -> "
         f"{'PASS' if res['all_series_pass'] else 'FAIL'})"]
    for s in res["series"]:
        L.append(f"   s{s['series']} start={s['start_order']} "
                 f"ref={s['ref_median_us']:7.3f}us cand={s['cand_median_us']:7.3f}us  "
                 f"pooled={s['pooled']:.4f} ab={s['ab_median']:.4f} "
                 f"ba={s['ba_median']:.4f} ob={s['order_balanced']:.4f} "
                 f"worst={s['worst']:.4f}")
    return "\n".join(L)
