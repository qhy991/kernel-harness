#!/usr/bin/env python3
"""Minimal driver to profile a single component under ncu/nsys.
Usage: pack_driver.py <M> <mode> <iters>   mode in {pack, run, gemm}
Builds frozen inputs once, warms up, then loops the chosen op `iters` times.
"""
import os, sys, importlib.util
import torch, deep_gemm
sys.path.insert(0, "/home/qinhaiyan/Kernel-Harness/testbench/harness")
import glm52_ops

CAND = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "candidate", "candidate.py"))
spec = importlib.util.spec_from_file_location("cand", CAND)
cand = importlib.util.module_from_spec(spec); spec.loader.exec_module(cand)

M = int(sys.argv[1]) if len(sys.argv) > 1 else 16
mode = sys.argv[2] if len(sys.argv) > 2 else "pack"
iters = int(sys.argv[3]) if len(sys.argv) > 3 else 5

inp = glm52_ops.build_inputs("moe_down", "decode", M, 65536, "cuda:0", 0)
x_fp8, w_fp8 = inp["x_fp8"], inp["w_fp8"]
x_scale, w_scale = inp["x_scale"], inp["w_scale"]
out, masked_m, expected_m = inp["out"], inp["masked_m"], inp["expected_m"]
n = w_fp8.shape[1]
xs, ws = cand._pack_scales(x_scale, w_scale, n)

if mode == "pack":
    fn = lambda: cand._pack_scales(x_scale, w_scale, n)
elif mode == "gemm":
    fn = lambda: deep_gemm.fp8_m_grouped_gemm_nt_masked((x_fp8, xs), (w_fp8, ws), out, masked_m, expected_m, disable_ue8m0_cast=True)
else:
    fn = lambda: cand.run(inp)

for _ in range(10):
    fn()
torch.cuda.synchronize()
for _ in range(iters):
    fn()
torch.cuda.synchronize()
print(f"done M={M} mode={mode} iters={iters}")
