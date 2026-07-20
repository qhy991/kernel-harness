#!/usr/bin/env python3
"""Standalone profiler for glm52/dsa_attn_decode stock sparse_prefill_fwd.

Builds the EXACT frozen inputs via glm52_ops.build_inputs (same seed the gate
uses), then either times the kernel span (CUDA events, L2-flushed) or runs a
single call for ncu/nsys capture. This measures the stock reference kernel only;
it does not touch the harness or the frozen candidate contract.

Usage:
  python profile_dsa.py --M 16 --mode time   [--iters 50]
  python profile_dsa.py --M 16 --mode single           # 1 call, for ncu/nsys
"""
from __future__ import annotations
import argparse, os, statistics, sys

HARNESS = os.environ.get("KDA_HARNESS_ROOT", "/home/qinhaiyan/Kernel-Harness")
sys.path.insert(0, os.path.join(HARNESS, "testbench", "harness"))

import torch
import glm52_ops


def build(M):
    return glm52_ops.build_inputs("dsa_attn", "decode", M, glm52_ops.DEFAULT_S,
                                  torch.device("cuda:0"), glm52_ops.DEFAULT_SEED)


def call(inp):
    from sgl_kernel.flash_mla import flash_mla_sparse_fwd
    return flash_mla_sparse_fwd(inp["q"], inp["kv"], inp["indices"],
                                inp["sm_scale"], inp["d_v"])


def time_kernel(M, iters):
    inp = build(M)
    # L2 flush buffer (B200 L2 ~ 60 MB; 256 MB scrub is plenty)
    flush = torch.empty(int(256 * 1024 * 1024), dtype=torch.int8, device="cuda:0")
    for _ in range(5):
        call(inp)
    torch.cuda.synchronize()
    times = []
    start = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    stop = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        flush.zero_()                       # cold-L2 between iters
        start[i].record()
        call(inp)
        stop[i].record()
    torch.cuda.synchronize()
    times = [start[i].elapsed_time(stop[i]) * 1e3 for i in range(iters)]  # us
    times.sort()
    p10 = times[int(0.10 * len(times))]
    p50 = statistics.median(times)
    p90 = times[int(0.90 * len(times))]
    bytes_hbm = glm52_ops.cost("dsa_attn", "decode", M, glm52_ops.DEFAULT_S)[1]
    util = bytes_hbm / (p50 * 1e-6) / 8.0e12
    print(f"[M={M}] span p10/p50/p90 = {p10:.3f}/{p50:.3f}/{p90:.3f} us  "
          f"bytes_hbm={bytes_hbm}  HBM_util@p50={util*100:.2f}%")


def single(M):
    inp = build(M)
    for _ in range(3):
        call(inp)
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_push(f"dsa_attn_decode_M{M}")
    call(inp)
    torch.cuda.nvtx.range_pop()
    torch.cuda.synchronize()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--M", type=int, default=16)
    ap.add_argument("--mode", choices=["time", "single"], default="time")
    ap.add_argument("--iters", type=int, default=50)
    a = ap.parse_args()
    if a.mode == "time":
        time_kernel(a.M, a.iters)
    else:
        single(a.M)
