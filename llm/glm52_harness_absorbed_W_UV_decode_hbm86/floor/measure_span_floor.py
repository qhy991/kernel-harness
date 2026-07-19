"""E1: tight characterization of the single-kernel CUPTI cold-L2 span floor.

BL-20260719-single-kernel-span-floor. The frozen gate (evaluate_task.py) reports
cand_us = median over `repeat` of [median over `iters` cold-L2 per-iteration
device-kernel spans], where span = max(kernel.end) - min(kernel.start) over every
kernel launched in the iteration window. For a single-kernel launch that is just
that kernel's CUPTI-reported device duration.

We measure several trivial kernels (each a single launch) to find the FLOOR: the
shortest span the gate can ever report for any candidate. A legal BMM candidate
must launch >=1 device kernel and do strictly more work, so its measured span is
>= this floor. If the floor exceeds the 86% ceilings, >86% is unreachable under
the frozen protocol -- independent of bandwidth efficiency.

Controls: each kernel measured with the cold-L2 flush ON (gate protocol) and OFF,
to show the ~2us floor is intrinsic to single-kernel CUPTI measurement, not the
L2-flush memset. Reports per-kernel median/min/max and the GLOBAL MIN span, then
the max achievable HBM% implied by that floor for both shapes.
"""
from __future__ import annotations

import argparse
import importlib.util
import statistics
import sys
from pathlib import Path

import torch
from torch.utils.cpp_extension import load_inline

HARNESS = Path("/home/qinhaiyan/Kernel-Harness/testbench/harness")


def _load_timing():
    spec = importlib.util.spec_from_file_location("_tb_timing", HARNESS / "timing.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_tb_timing"] = mod
    spec.loader.exec_module(mod)
    return mod


tb = _load_timing()

SRC = r"""
#include <torch/extension.h>
__global__ void noop_kernel() {}
__global__ void write_one(int* p) { if (threadIdx.x==0 && blockIdx.x==0) p[0] = 1; }
void launch_noop(long b, long t){ noop_kernel<<<(int)b,(int)t>>>(); }
void launch_write_one(torch::Tensor p){ write_one<<<1,1>>>(p.data_ptr<int>()); }
"""
_ext = load_inline(name="e1_floor_uv",
                   cpp_sources="void launch_noop(long b,long t); void launch_write_one(torch::Tensor p);",
                   cuda_sources=SRC, functions=["launch_noop", "launch_write_one"], verbose=False)


def measure(fn, repeat, warmup, iters, cold):
    per_iter_medians = []
    bench = tb.bench_gpu_time_with_cupti if tb._HAVE_CUPTI else tb.bench_time_with_cuda_events
    for _ in range(repeat):
        times = bench(fn, warmup=warmup, rep=iters, setup=None, cold_l2_cache=cold, device="cuda") \
            if tb._HAVE_CUPTI else bench(fn, warmup=warmup, rep=iters, setup=None, device="cuda")
        per_iter_medians.append(statistics.median(times) * 1e3)  # us
    return per_iter_medians


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=30)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=3)
    args = ap.parse_args()

    torch.cuda.set_device(0)
    print(f"device: {torch.cuda.get_device_name(0)}  CUPTI={tb._HAVE_CUPTI}")
    sm = torch.cuda.get_device_properties(0).multi_processor_count
    print(f"SMs={sm}  protocol warmup={args.warmup} iters={args.iters} repeat={args.repeat}")
    print()

    HBM = 8.0e12
    b16, b32 = 9_437_184, 10_485_760
    ceil16, ceil32 = 1.371683721, 1.524093023
    p = torch.zeros(1, dtype=torch.int32, device="cuda")

    kernels = [
        ("noop<<<1,1>>>", lambda: _ext.launch_noop(1, 1)),
        ("noop<<<1,1024>>>", lambda: _ext.launch_noop(1, 1024)),
        ("noop<<<148,1024>>>", lambda: _ext.launch_noop(sm, 1024)),
        ("write_one<<<1,1>>>", lambda: _ext.launch_write_one(p)),
    ]

    global_min = float("inf")
    print(f"{'kernel':>20} {'flush':>6} {'median':>8} {'min':>8} {'max':>8}")
    for name, fn in kernels:
        for cold in (True, False):
            s = measure(fn, args.repeat, args.warmup, args.iters, cold)
            med, mn, mx = statistics.median(s), min(s), max(s)
            if cold:
                global_min = min(global_min, mn)
            print(f"{name:>20} {'ON' if cold else 'OFF':>6} {med:>8.4f} {mn:>8.4f} {mx:>8.4f}")

    print()
    print(f"GLOBAL MIN single-kernel span (flush ON) = {global_min:.4f} us")
    print(f"  M16 ceiling < {ceil16:.6f} us   M32 ceiling < {ceil32:.6f} us")
    print(f"  floor > M16 ceiling? {global_min > ceil16}   floor > M32 ceiling? {global_min > ceil32}")
    print(f"  max achievable HBM%% at this floor:  "
          f"M16 = {b16/(global_min*1e-6)/HBM*100:.2f}%%   M32 = {b32/(global_min*1e-6)/HBM*100:.2f}%%")


if __name__ == "__main__":
    main()
