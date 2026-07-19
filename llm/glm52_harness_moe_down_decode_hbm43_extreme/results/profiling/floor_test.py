#!/usr/bin/env python3
"""Floor test: does removing the 786KB broadcast write break the ~2.6us pack floor?
Compares device-span of: full fused pack (broadcast ws) vs compact pack (6KB wc, no
broadcast) vs an empty-ish reference. If compact ~= full, the floor is fixed launch/
read/drain overhead (the broadcast is NOT the bottleneck), so a compact-scale DeepGEMM
interface would not help either. DIAGNOSTIC.
"""
import os, sys, statistics, importlib.util
import torch
sys.path.insert(0, "/home/qinhaiyan/Kernel-Harness/testbench/harness")
import glm52_ops, timing as tbtiming
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
# Load the ARCHIVED native CUDA pack (has _EXT / pack_compact_cuda); the shipped
# candidate/ is the Triton seed after the no-go revert and has no _EXT.
spec = importlib.util.spec_from_file_location(
    "cuda_cand", os.path.join(ROOT, "results", "attempts", "cuda_native_pack", "candidate.py"))
cand = importlib.util.module_from_spec(spec); spec.loader.exec_module(cand)
EXT = cand._EXT
DEV = "cuda:0"

def med_us(fn, rep=60):
    return statistics.median(tbtiming.bench_gpu_time_with_cupti(fn, warmup=15, rep=rep, cold_l2_cache=True, device=DEV)) * 1000.0

for M in (16, 32):
    inp = glm52_ops.build_inputs("moe_down", "decode", M, 65536, DEV, 0)
    xsc, wsc = inp["x_scale"], inp["w_scale"]
    n = inp["w_fp8"].shape[1]
    E, xm, kb = xsc.shape; k4 = kb // 4; NB = wsc.shape[1]
    xs, ws = cand._alloc_packed(xsc, wsc, n)              # full (broadcast ws 786KB)
    xs2 = torch.empty_strided((E, xm, k4), (xm*k4, 1, xm), dtype=torch.int32, device=DEV)
    wc = torch.empty_strided((E, NB, k4), (NB*k4, 1, NB), dtype=torch.int32, device=DEV)  # compact 6KB
    full = med_us(lambda: EXT.pack_scales_cuda(xsc, wsc, xs, ws, n, 256, 1, 0))
    comp = med_us(lambda: EXT.pack_compact_cuda(xsc, wsc, xs2, wc, 256))
    print(f"M={M}: full-pack(broadcast 786KB) = {full:.3f}us | compact-pack(6KB, no broadcast) = {comp:.3f}us | delta = {full-comp:.3f}us")
