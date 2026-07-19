"""Single-kernel CUPTI cold-L2 span-floor measurement for glm52/absorbed_W_UV_decode.

Applies BL-20260719-single-kernel-span-floor. Reuses the harness timing.py
protocol VERBATIM (warmup=3, iterations=30 inner, cold_l2_cache=True) and
replicates evaluate_task.py's outer loop: repeat=10 samples, each the median of
30 cold-L2 per-iteration device-kernel spans; the reported figure is the median
of those 10 (median-of-medians), exactly as the gate computes cand_us.

We measure the physical floor for THIS task's byte model:
  bytes_hbm(M16) = 9,437,184   bytes_hbm(M32) = 10,485,760
against the strict-86% latency ceilings:
  M16 < 1.371683721 us          M32 < 1.524093023 us

Kernels timed (single kernel each, so span == that kernel's device duration):
  noop_1_1        : __global__ noop<<<1,1>>>            -- absolute launch/retire floor
  noop_full       : __global__ noop<<<148,1024>>>       -- full-grid empty-launch floor
  read <nbytes>   : one grid-stride read-reduce over exactly <nbytes> of DRAM,
                    cold L2 -> the shortest legal single-kernel span for that traffic.
A legal BMM must move at least bytes_hbm through HBM, so read(bytes_hbm) is the
hard lower bound on any correct single-kernel candidate's latency.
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
    sys.modules["_tb_timing"] = mod  # dataclass decorator needs the module registered first
    spec.loader.exec_module(mod)
    return mod


tb_timing = _load_timing()

CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void noop_kernel() {}

// Grid-stride read-reduce over uint4 (16 B/thread-step). The accumulator feeds a
// global write so nvcc cannot elide the loads: this is a pure DRAM-read kernel.
__global__ void read_reduce_kernel(const uint4* __restrict__ x, long n4, unsigned int* __restrict__ out) {
    unsigned int acc = 0;
    long stride = (long)blockDim.x * gridDim.x;
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
        uint4 v = x[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    __shared__ unsigned int s[1024];
    s[threadIdx.x] = acc;
    __syncthreads();
    for (int o = blockDim.x >> 1; o > 0; o >>= 1) {
        if (threadIdx.x < o) s[threadIdx.x] ^= s[threadIdx.x + o];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicXor(out, s[0]);
}

void launch_noop(long blocks, long threads) {
    noop_kernel<<<(int)blocks, (int)threads>>>();
}

void launch_read(torch::Tensor x, torch::Tensor out, long blocks, long threads) {
    long n4 = x.numel() / 16;  // x is int8; 16 bytes per uint4
    read_reduce_kernel<<<(int)blocks, (int)threads>>>(
        reinterpret_cast<const uint4*>(x.data_ptr<int8_t>()), n4,
        reinterpret_cast<unsigned int*>(out.data_ptr<int>()));
}
"""

_ext = load_inline(
    name="floor_kernels_uv",
    cpp_sources="""
void launch_noop(long blocks, long threads);
void launch_read(torch::Tensor x, torch::Tensor out, long blocks, long threads);
""",
    cuda_sources=CUDA_SRC,
    functions=["launch_noop", "launch_read"],
    verbose=False,
)


def measure(fn, repeat=10, warmup=3, iters=30):
    """median-of-medians us, plus lo/hi of the 10 samples, matching the gate."""
    samples = [tb_timing.time_runnable(fn, setup=None, warmup=warmup, rep=iters, device="cuda")
               for _ in range(repeat)]
    med = statistics.median(samples) * 1e3   # ms -> us
    lo, hi = min(samples) * 1e3, max(samples) * 1e3
    return med, lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=10)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=3)
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    print(f"device: {torch.cuda.get_device_name(0)}")
    props = torch.cuda.get_device_properties(0)
    sm = props.multi_processor_count
    print(f"SMs={sm}  L2={props.L2_cache_size/1e6:.1f} MB  "
          f"protocol=cupti-cold-l2 warmup={args.warmup} iters={args.iters} repeat={args.repeat}")
    print(f"CUPTI available: {tb_timing._HAVE_CUPTI}")
    print()

    HBM = 8.0e12
    ceil_m16, ceil_m32 = 1.371683721, 1.524093023
    bytes_m16, bytes_m32 = 9_437_184, 10_485_760

    out = torch.zeros(1, dtype=torch.int32, device=dev)

    # A read buffer big enough for the largest case; sub-cases read a prefix view.
    def make_read_fn(nbytes, blocks, threads):
        assert nbytes % 16 == 0
        buf = torch.randint(-128, 127, (nbytes,), dtype=torch.int8, device=dev)
        return lambda: _ext.launch_read(buf, out, blocks, threads)

    # full-occupancy launch config for read kernels
    blocks, threads = sm * 4, 1024

    rows = []
    # E1 empty-kernel floors
    rows.append(("noop_1_1", measure(lambda: _ext.launch_noop(1, 1), args.repeat, args.warmup, args.iters), None))
    rows.append(("noop_full_148x1024", measure(lambda: _ext.launch_noop(sm, 1024), args.repeat, args.warmup, args.iters), None))

    # E2 streaming floors at exactly bytes_hbm, plus B-only and a large asymptotic ref
    for label, nb in [("read_bytes_hbm_M16", bytes_m16),
                      ("read_bytes_hbm_M32", bytes_m32),
                      ("read_B_only_8.39MB", 8_388_608),
                      ("read_large_256MB", 256*1024*1024)]:
        fn = make_read_fn(nb, blocks, threads)
        rows.append((label, measure(fn, args.repeat, args.warmup, args.iters), nb))

    print(f"{'kernel':>22} {'median_us':>10} {'lo_us':>8} {'hi_us':>8} {'GB/s':>9} {'%of8TB/s':>9}")
    for label, (med, lo, hi), nb in rows:
        if nb:
            gbps = nb / (med * 1e-6) / 1e9
            pct = (nb / (med * 1e-6)) / HBM * 100
            print(f"{label:>22} {med:>10.4f} {lo:>8.4f} {hi:>8.4f} {gbps:>9.1f} {pct:>8.2f}%")
        else:
            print(f"{label:>22} {med:>10.4f} {lo:>8.4f} {hi:>8.4f} {'-':>9} {'-':>9}")

    print()
    print("=== floor vs strict-86% ceilings ===")
    print(f"  M16 ceiling < {ceil_m16:.6f} us   (bytes_hbm={bytes_m16})")
    print(f"  M32 ceiling < {ceil_m32:.6f} us   (bytes_hbm={bytes_m32})")
    read16 = next(m for l, (m, _, _), _ in rows if l == "read_bytes_hbm_M16")
    read32 = next(m for l, (m, _, _), _ in rows if l == "read_bytes_hbm_M32")
    print(f"  read(bytes_hbm M16) = {read16:.4f} us  -> "
          f"{'BELOW ceiling (headroom)' if read16 < ceil_m16 else 'ABOVE ceiling => physical no-go for M16'}")
    print(f"  read(bytes_hbm M32) = {read32:.4f} us  -> "
          f"{'BELOW ceiling (headroom)' if read32 < ceil_m32 else 'ABOVE ceiling => physical no-go for M32'}")


if __name__ == "__main__":
    main()
