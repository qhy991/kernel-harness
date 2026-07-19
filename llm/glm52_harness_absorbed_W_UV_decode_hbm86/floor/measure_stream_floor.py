"""E2 (proper): best-achievable single-kernel span for moving exactly bytes_hbm,
at boost clocks, under the frozen gate protocol. This is the BW-bound floor.

A legal FP8 BMM candidate must read A_fp8+B_fp8 and write the BF16 output = at
least bytes_hbm of HBM traffic, AND do the multiply-accumulate + dequant. So the
best pure-streaming kernel that only MOVES bytes_hbm (no compute, no scales) is a
strict lower bound on any correct candidate's latency. If even that cannot get
under the 86% ceiling on an idle-but-boosted GPU, >86% is physically unreachable.

Kernels (single launch each): a tuned vectorized grid-stride read (config swept,
best kept) and a cudaMemcpy D2D cross-check (highly optimized copy engine path).
Reports best span + implied HBM%% for bytes_hbm(M16/M32), B-only, and a large
asymptotic buffer. Logs SM clock so we know the boost state during measurement.
"""
from __future__ import annotations

import argparse
import importlib.util
import statistics
import subprocess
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
#include <cuda_runtime.h>

// Vectorized grid-stride read; UNROLL INDEPENDENT accumulators so the loads
// pipeline (no serial dependency chain), making the kernel bandwidth-bound.
template<int UNROLL>
__global__ void read_kernel(const uint4* __restrict__ x, long n4, unsigned int* __restrict__ out) {
    unsigned int acc[UNROLL];
    #pragma unroll
    for (int u = 0; u < UNROLL; ++u) acc[u] = 0;
    long stride = (long)blockDim.x * gridDim.x;
    long base = (long)blockIdx.x * blockDim.x + threadIdx.x;
    for (long i = base; i < n4; i += stride * UNROLL) {
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            long idx = i + (long)u * stride;
            if (idx < n4) { uint4 v = x[idx]; acc[u] ^= v.x ^ v.y ^ v.z ^ v.w; }
        }
    }
    unsigned int r = 0;
    #pragma unroll
    for (int u = 0; u < UNROLL; ++u) r ^= acc[u];
    if (r == 0xFFFFFFFFu) out[0] = r;   // keep loads live; never actually writes in practice
}

void launch_read(torch::Tensor x, torch::Tensor out, long blocks, long threads, int unroll) {
    long n4 = x.numel() / 16;
    auto p = reinterpret_cast<const uint4*>(x.data_ptr<int8_t>());
    auto o = reinterpret_cast<unsigned int*>(out.data_ptr<int>());
    if (unroll == 1) read_kernel<1><<<(int)blocks,(int)threads>>>(p,n4,o);
    else if (unroll == 2) read_kernel<2><<<(int)blocks,(int)threads>>>(p,n4,o);
    else if (unroll == 4) read_kernel<4><<<(int)blocks,(int)threads>>>(p,n4,o);
    else read_kernel<8><<<(int)blocks,(int)threads>>>(p,n4,o);
}
"""
_ext = load_inline(name="stream_floor_uv2",
                   cpp_sources="void launch_read(torch::Tensor x, torch::Tensor out, long blocks, long threads, int unroll);",
                   cuda_sources=SRC, functions=["launch_read"], verbose=False)


def med_of_med(fn, repeat, warmup, iters):
    s = [tb.time_runnable(fn, setup=None, warmup=warmup, rep=iters, device="cuda") for _ in range(repeat)]
    return statistics.median(s) * 1e3, min(s) * 1e3, max(s) * 1e3  # us


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=10)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--gpu", type=int, default=0, help="physical index for clock logging")
    args = ap.parse_args()

    torch.cuda.set_device(0)
    sm = torch.cuda.get_device_properties(0).multi_processor_count
    print(f"device: {torch.cuda.get_device_name(0)}  SMs={sm}  CUPTI={tb._HAVE_CUPTI}")
    clk = subprocess.run(["nvidia-smi","-i",str(args.gpu),"--query-gpu=clocks.sm","--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip()
    print(f"SM clock (spot, physical GPU {args.gpu}) = {clk} MHz  (gate protocol pins this to boost during the loop)")
    print()

    HBM = 8.0e12
    b16, b32 = 9_437_184, 10_485_760
    ceil16, ceil32 = 1.371683721, 1.524093023
    out = torch.zeros(1, dtype=torch.int32, device="cuda")

    def best_read(nbytes):
        buf = torch.randint(-128, 127, (nbytes,), dtype=torch.int8, device="cuda")
        best = None
        for blocks in (sm, sm*2, sm*4):
            for threads in (128, 256, 512):
                for unroll in (2, 4, 8):
                    fn = (lambda b=blocks, t=threads, u=unroll: _ext.launch_read(buf, out, b, t, u))
                    med, lo, hi = med_of_med(fn, args.repeat, args.warmup, args.iters)
                    if best is None or med < best[0]:
                        best = (med, lo, hi, blocks, threads, unroll)
        return best

    def memcpy_span(nbytes):
        src = torch.randint(-128, 127, (nbytes,), dtype=torch.int8, device="cuda")
        dst = torch.empty_like(src)
        fn = lambda: dst.copy_(src)   # single D2D memcpy; reads nbytes + writes nbytes
        return med_of_med(fn, args.repeat, args.warmup, args.iters)

    print(f"{'case':>22} {'best_us':>9} {'lo':>7} {'hi':>7} {'cfg(bl,th,un)':>16} {'GB/s':>8} {'%8TB/s':>8}")
    results = {}
    for label, nb in [("read bytes_hbm M16", b16), ("read bytes_hbm M32", b32),
                      ("read B-only 8.39MB", 8_388_608), ("read large 256MB", 256*1024*1024)]:
        med, lo, hi, bl, th, un = best_read(nb)
        gbps = nb/(med*1e-6)/1e9; pct = nb/(med*1e-6)/HBM*100
        results[label] = med
        print(f"{label:>22} {med:>9.4f} {lo:>7.4f} {hi:>7.4f} {f'{bl},{th},{un}':>16} {gbps:>8.1f} {pct:>7.2f}%")

    # memcpy cross-check (2x traffic: read+write). Report effective one-way BW = 2*nbytes/span.
    for label, nb in [("memcpy B 8.39MB", 8_388_608)]:
        med, lo, hi = memcpy_span(nb)
        gbps = 2*nb/(med*1e-6)/1e9; pct = 2*nb/(med*1e-6)/HBM*100
        print(f"{label:>22} {med:>9.4f} {lo:>7.4f} {hi:>7.4f} {'copyengine':>16} {gbps:>8.1f} {pct:>7.2f}%  (2x traffic)")

    print()
    print("=== BW-bound floor vs strict-86% ceilings (a real FP8 BMM is strictly slower) ===")
    print(f"  M16 ceiling < {ceil16:.6f} us  |  best read(bytes_hbm M16) = {results['read bytes_hbm M16']:.4f} us"
          f"  -> {'HEADROOM' if results['read bytes_hbm M16'] < ceil16 else 'ABOVE ceiling => no-go'}")
    print(f"  M32 ceiling < {ceil32:.6f} us  |  best read(bytes_hbm M32) = {results['read bytes_hbm M32']:.4f} us"
          f"  -> {'HEADROOM' if results['read bytes_hbm M32'] < ceil32 else 'ABOVE ceiling => no-go'}")


if __name__ == "__main__":
    main()
