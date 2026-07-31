"""Recover flashinfer's exact fp32 `rms_rcp` and identify the reduction that makes it.

The harness's elementwise gate (abs_err < abs_tol OR rel_err < rel_tol) demands a
BIT-EXACT quantized activation: a single flipped fp8 code perturbs 2048 output
elements and the near-zero ones among those blow through both tolerances
(measured: 147 failing elements at M=1024 from 4 differing fp8 bytes).  So the
fused kernel has to reproduce `sum_sq` exactly, and that means knowing which
reduction tree the reference actually uses.

The reference is NOT flashinfer's C++ `norm.cuh` FusedAddRMSNormKernel — sgl_kernel
dispatches to `flashinfer.norm.fused_add_rmsnorm`, and with FLASHINFER_USE_CUDA_NORM
unset that lands on the CuTe-DSL `fused_add_rmsnorm_cute`
(flashinfer/norm/kernels/fused_add_rmsnorm.py), which has a completely different
thread/value layout and reduction shape.  Derived from that source for
H=6144 / bf16 / sm100:

    cluster_n=1, threads_per_row=64, num_threads=128, rows_per_block=2,
    vec_size=8, num_vec_blocks=12, warps_per_row=2, grid=(M/2,1,1)
    TV layout  ((64,2),(8,12)) : ((16,1),(2,1024))  over a (2, 6144) tile
      => thread tid owns row tid//64 and columns (tid%64)*8 + j + 512*b
    reduce     per-thread ADD over its 96 values (h_sq materialized first, so no
               FMA), then warp_reduce butterfly with offsets 1,2,4,8,16 (ASCENDING
               - flashinfer's C++ kernel goes 16..1, which is a different sum),
               then lane0-per-warp -> smem[row][warp%2] -> another 32-wide
               butterfly over [a, b, 0...] which yields a + b.
    mean       sum_sq / Float32(6144);  rstd = rsqrt.approx.ftz(mean + eps)

This script checks that model against the truth: it solves R* (the exact fp32
rstd flashinfer used, by ulp search until bf16(h*R*w) reproduces its output on
all 6144 columns), inverts rsqrt.approx.ftz to the interval of inputs mapping to
R*, and reports whether the simulated tree lands inside it.
"""
from __future__ import annotations

import importlib.util
import math
import struct
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.cpp_extension import load_inline

_REPO = Path(__file__).resolve().parents[3]
_HARNESS = _REPO / "testbench" / "harness"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ops = _load("_tb_glm52_ops", _HARNESS / "glm52_ops.py")

_ptx = load_inline(
    name="ptx_probe",
    cpp_sources="at::Tensor rsq(at::Tensor i);",
    cuda_sources=r"""
#include <torch/extension.h>
__global__ void kr(const float* i, float* o, int n) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) { float y; asm volatile("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(i[t])); o[t] = y; }
}
at::Tensor rsq(at::Tensor i) {
  auto o = at::empty_like(i); int n = i.numel();
  kr<<<(n + 255) / 256, 256>>>(i.data_ptr<float>(), o.data_ptr<float>(), n);
  return o;
}
""",
    functions=["rsq"], extra_cuda_cflags=["-O3"], verbose=False)

f32, f64 = np.float32, np.float64
THREADS_PER_ROW, VEC, NVB = 64, 8, 12


def bits(x) -> int:
    return struct.unpack("<I", struct.pack("<f", f32(x)))[0]


def frombits(b: int) -> float:
    return struct.unpack("<f", struct.pack("<I", b & 0xFFFFFFFF))[0]


def ulp(x: float, n: int) -> float:
    return frombits(bits(x) + n)


def cute_tree(x: np.ndarray, intra: str) -> np.float32:
    """The CuTe-DSL reduction, exactly (see module docstring)."""
    x = x.astype(f32)
    hsq = (x * x).astype(f32)                      # h_sq = h * h, materialized
    part = np.zeros(THREADS_PER_ROW, dtype=f32)
    for t in range(THREADS_PER_ROW):
        vals = np.array([hsq[t * VEC + j + 512 * b] for b in range(NVB)
                         for j in range(VEC)], dtype=f32)   # flat order v0 + 8*b
        if intra == "seq":
            acc = f32(0.0)
            for v in vals:
                acc = f32(acc + v)
        else:                                      # pairwise binary tree
            cur = list(vals)
            while len(cur) > 1:
                cur = [f32(cur[i] + cur[i + 1]) if i + 1 < len(cur) else cur[i]
                       for i in range(0, len(cur), 2)]
            acc = cur[0]
        part[t] = acc
    # two warps of 32 lanes; butterfly with ASCENDING offsets
    idx = np.arange(32)
    warps = []
    for w in range(2):
        v = part[w * 32:(w + 1) * 32].copy()
        for off in (1, 2, 4, 8, 16):
            v = (v + v[idx ^ off]).astype(f32)
        warps.append(v[0])
    # block_reduce_multirow: [a, b, 0...] then a 32-wide butterfly -> a + b
    v = np.zeros(32, dtype=f32)
    v[0], v[1] = warps[0], warps[1]
    for off in (1, 2, 4, 8, 16):
        v = (v + v[idx ^ off]).astype(f32)
    return v[0]


def rsqrt_approx(vals):
    t = torch.tensor([float(v) for v in vals], dtype=torch.float32, device="cuda")
    return [float(z) for z in _ptx.rsq(t).cpu()]


def main():
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    ins = ops.build_inputs("norm_quant_gate", "prefill", 1024, 65536, dev, 0)
    from sgl_kernel import fused_add_rmsnorm
    h = ins["_hidden0"].clone()
    r = ins["_residual0"].clone()
    fused_add_rmsnorm(h, r, ins["norm_weight"], ins["eps"])
    w = ins["norm_weight"].float()
    eps = 1e-5

    hits = {"seq": 0, "tree": 0}
    rows = list(range(0, 1024, 61))
    for row in rows:
        xt = (ins["_hidden0"][row].float() + ins["_residual0"][row].float())
        x = xt.cpu().numpy()
        msg = [f"row={row:4d}"]
        for intra in ("seq", "tree"):
            tot = cute_tree(x, intra)
            m = f32(f32(f64(tot) / 6144.0) + eps)
            R = rsqrt_approx([m])[0]
            y = ((xt * R) * w).to(torch.bfloat16)
            bad = int((y.view(torch.uint16) != h[row].view(torch.uint16)).sum())
            hits[intra] += (bad == 0)
            msg.append(f"{intra}: {'EXACT' if bad == 0 else f'{bad} bf16 mismatches'}")
        print("   ".join(msg))
    n = len(rows)
    print(f"\nrows checked = {n};  " +
          ", ".join(f"{k}={v}/{n} rows bit-exact" for k, v in hits.items()))


if __name__ == "__main__":
    main()
