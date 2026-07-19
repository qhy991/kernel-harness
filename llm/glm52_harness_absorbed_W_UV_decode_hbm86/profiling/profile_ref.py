"""Build the exact frozen inputs and call the reference bmm_fp8, for NCU profiling.
NCU (default) flushes L2 and replays each kernel in isolation -> cold-L2 metrics,
matching the gate's timing protocol. We warm up (JIT/autotune) then issue the
profiled calls; --launch-skip drops the warmup launches.
"""
from __future__ import annotations
import argparse, importlib.util, sys
from pathlib import Path
import torch

HARN = Path("/home/qinhaiyan/Kernel-Harness/testbench/harness")


def _load(name):
    spec = importlib.util.spec_from_file_location(f"_tb_{name}", HARN / f"{name}.py")
    m = importlib.util.module_from_spec(spec); sys.modules[f"_tb_{name}"] = m
    spec.loader.exec_module(m); return m


ops = _load("glm52_ops")
from sgl_kernel import bmm_fp8

ap = argparse.ArgumentParser()
ap.add_argument("--M", type=int, default=16)
ap.add_argument("--warmup", type=int, default=3)
ap.add_argument("--calls", type=int, default=2)
a = ap.parse_args()

torch.cuda.set_device(0)
inp = ops.build_inputs("absorbed_W_UV", "decode", a.M, 65536, torch.device("cuda"), 0)
A, B, As, Bs = inp["A_fp8"], inp["B_fp8"], inp["A_scale"], inp["B_scale"]
print(f"M={a.M}  A{tuple(A.shape)} B{tuple(B.shape)} dtype={A.dtype}")

for _ in range(a.warmup):
    o = bmm_fp8(A, B, As, Bs, torch.bfloat16)
torch.cuda.synchronize()
torch.cuda.nvtx.range_push("PROFILE_ME")
for _ in range(a.calls):
    o = bmm_fp8(A, B, As, Bs, torch.bfloat16)
torch.cuda.synchronize()
torch.cuda.nvtx.range_pop()
print("done", tuple(o.shape), o.dtype)
