"""True HBM read ceiling for 8.39 MB, flat and vectorized, vs the 2D tiled read.

If the flat read is much faster than the 2D fp8-tiled read, the GEMM's ~8-9us is a
vectorization/access-pattern problem (fixable in source), not an HBM limit.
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
def flat_read(w_ptr, o_ptr, n_elem, BLOCK: tl.constexpr, GRID: tl.constexpr):
    pid = tl.program_id(0)
    acc = tl.zeros((BLOCK,), dtype=tl.int32)
    # grid-stride over int32 view (4 fp8 bytes per int32 -> 128-bit coalesced loads)
    base = pid * BLOCK
    stride = GRID * BLOCK
    for off in tl.range(0, n_elem, stride):
        idx = base + off + tl.arange(0, BLOCK)
        acc += tl.load(w_ptr + idx, mask=idx < n_elem, other=0)
    tl.store(o_ptr + pid, tl.sum(acc))


def bench(dev, wi, n_elem, grid, BLOCK, warps, stages):
    o = torch.empty(grid, dtype=torch.int32, device=dev)
    def call():
        flat_read[(grid,)](wi, o, n_elem, BLOCK=BLOCK, GRID=grid, num_warps=warps, num_stages=stages)
    s = [tmg.time_runnable(call, warmup=3, rep=30, device=dev) for _ in range(6)]
    return statistics.median(s) * 1e3


def main():
    dev = torch.device("cuda:0")
    N, K = 4096, 2048
    nbytes = N * K
    w = torch.randint(0, 255, (nbytes,), dtype=torch.uint8, device=dev)
    wi = w.view(torch.int32)
    n_elem = wi.numel()          # bytes/4
    print(f"W = {nbytes/1e6:.2f} MB; target 15%% = <7.13us; SOL(8TB/s) = {nbytes/8e12*1e6:.3f}us")
    for grid, BLOCK, warps, stages in [(148,256,8,4),(296,256,8,4),(592,256,8,4),
                                       (148,512,8,6),(296,512,8,6),(1024,128,4,4),
                                       (2048,64,4,4),(592,512,8,4)]:
        us = bench(dev, wi, n_elem, grid, BLOCK, warps, stages)
        gbs = nbytes / (us * 1e-6) / 1e9
        print(f"  grid={grid:5d} BLOCK={BLOCK:4d} w{warps} s{stages}: {us:7.3f}us  "
              f"{gbs:6.0f} GB/s  {gbs/8000*100:5.1f}% of peak")


if __name__ == "__main__":
    main()
