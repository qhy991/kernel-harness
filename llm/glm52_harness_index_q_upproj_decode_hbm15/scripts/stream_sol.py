"""Isolate the W-streaming HBM bandwidth ceiling for this problem's memory pattern.

Reads all of w_fp8[N,K] tiled by BLOCK_N, trivial reduce to a scalar per tile — no
MMA, no scales, no reduction traffic. Tells us the best HBM bandwidth achievable
before any GEMM/scale/reduction overhead, i.e. whether 15% (needs ~1.2 TB/s
counted) is even reachable in Triton for this access pattern.
"""
from __future__ import annotations
import importlib.util, sys, statistics
from pathlib import Path
import torch, triton
import triton.language as tl

H = Path("/home/qinhaiyan/Kernel-Harness/testbench/harness")
def load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s)
    sys.modules[n] = m; s.loader.exec_module(m); return m
tmg = load("t", H / "timing.py")


@triton.jit
def stream(w_ptr, o_ptr, stride_wn, stride_wk,
           BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, NK: tl.constexpr):
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
    for kb in tl.range(NK):
        wp = w_ptr + offs_n[:, None] * stride_wn + (kb * BLOCK_K + offs_k)[None, :] * stride_wk
        acc += tl.load(wp).to(tl.float32)
    tl.store(o_ptr + pid, tl.sum(acc))


def main():
    dev = torch.device("cuda:0")
    N, K = 4096, 2048
    w = torch.randint(0, 20, (N, K), dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
    print(f"W = {N}x{K} fp8 = {N*K/1e6:.2f} MB; peak 8 TB/s; 15%% counted needs ~1.2 TB/s")
    for BLOCK_N, warps, stages in [(128,4,3),(64,4,3),(32,4,4),(16,4,4),
                                   (256,8,4),(128,8,6),(64,8,6),(32,8,8),(128,8,3)]:
        ntiles = N // BLOCK_N
        o = torch.empty(ntiles, dtype=torch.float32, device=dev)
        def call():
            stream[(ntiles,)](w, o, w.stride(0), w.stride(1),
                              BLOCK_N=BLOCK_N, BLOCK_K=128, NK=K // 128,
                              num_warps=warps, num_stages=stages)
        s = [tmg.time_runnable(call, warmup=3, rep=30, device=dev) for _ in range(6)]
        us = statistics.median(s) * 1e3
        gbs = (N * K) / (us * 1e-9) / 1e9
        print(f"  BLOCK_N={BLOCK_N:4d} w{warps} s{stages}: {us:7.3f}us  {gbs:6.0f} GB/s  "
              f"{gbs/8000*100:5.1f}% of peak  ({ntiles} CTAs)")


if __name__ == "__main__":
    main()
