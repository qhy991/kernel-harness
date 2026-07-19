"""Isolate the CUTLASS (swap-AB) FP8 BMM kernel's own device duration via NCU.
Column-major B is materialized ONCE outside the profiled region (so the transpose
copy is not in the NVTX window); NCU then reports the pure CUTLASS GEMM kernel
duration + DRAM% for this exact shape. This is the fairest read on the swap-AB
CUTLASS path Codex flagged. Numeric correctness is not the point here (layout
convention differs) -- the shape/traffic, hence the span, are representative.
"""
from __future__ import annotations
import argparse, importlib.util, sys
from pathlib import Path
import torch
HARN = Path("/home/qinhaiyan/Kernel-Harness/testbench/harness")
def _load(n):
    s = importlib.util.spec_from_file_location(f"_tb_{n}", HARN / f"{n}.py")
    m = importlib.util.module_from_spec(s); sys.modules[f"_tb_{n}"] = m; s.loader.exec_module(m); return m
ops = _load("glm52_ops")
import flashinfer
ap = argparse.ArgumentParser(); ap.add_argument("--M", type=int, default=16); a = ap.parse_args()
torch.cuda.set_device(0)
inp = ops.build_inputs("absorbed_W_UV", "decode", a.M, 65536, torch.device("cuda"), 0)
A, B, As, Bs = inp["A_fp8"], inp["B_fp8"], inp["A_scale"], inp["B_scale"]
Bcm = B.transpose(-1, -2).contiguous().transpose(-1, -2)  # column-major (b,k,n), materialized once
for _ in range(3):
    o = flashinfer.bmm_fp8(A, Bcm, As, Bs, torch.bfloat16, backend="cutlass")
torch.cuda.synchronize()
torch.cuda.nvtx.range_push("PROFILE_ME")
for _ in range(2):
    o = flashinfer.bmm_fp8(A, Bcm, As, Bs, torch.bfloat16, backend="cutlass")
torch.cuda.synchronize()
torch.cuda.nvtx.range_pop()
print("cutlass done", tuple(o.shape))
