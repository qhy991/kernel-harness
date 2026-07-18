"""NCU/nsys profiling target: isolate masked-grouped-GEMM launches.

Usage: python ncu_target.py <M> [variant] [n_iters]
  variant: 'baseline' (default) uses deep_gemm default knobs; 'pdl' sets pdl=True.
  n_iters: number of calls inside the cudaProfilerStart/Stop region (default 1).

Warms up (triggers DeepGEMM JIT compile + caches the kernel), then marks n_iters
reference calls with cudaProfilerStart/Stop so `ncu --profile-from-start off` or
`nsys --capture-range=cudaProfilerApi` captures only the steady-state kernels.
"""
from __future__ import annotations

import sys

import torch
import deep_gemm

import common as C


def main():
    M = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
    variant = sys.argv[2] if len(sys.argv) > 2 else "baseline"
    n_iters = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    if variant == "pdl":
        deep_gemm.set_pdl(True)

    inputs = C.build(M)

    def call():
        out = inputs["out"]
        deep_gemm.fp8_m_grouped_gemm_nt_masked(
            (inputs["x_fp8"], inputs["x_scale"]),
            (inputs["w_fp8"], inputs["w_scale"]),
            out, inputs["masked_m"], inputs["expected_m"])
        return out

    # Warmup: JIT compile + cache, and steady clocks.
    for _ in range(10):
        call()
    torch.cuda.synchronize()

    torch.cuda.profiler.start()
    for _ in range(n_iters):
        call()
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()
    print(f"profiled M={M} variant={variant} n_iters={n_iters}")


if __name__ == "__main__":
    main()
