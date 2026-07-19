#!/usr/bin/env python3
"""Dump the per-kernel CUPTI activity for ONE run() iteration of the seed, so we can
see exactly which kernels run, their device durations, and the gaps between them.
DIAGNOSTIC ONLY. Writes a table to stdout.
"""
import os, sys, importlib.util
from functools import partial
import torch, deep_gemm

sys.path.insert(0, "/home/qinhaiyan/Kernel-Harness/testbench/harness")
import glm52_ops
from cupti import cupti

CAND = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "candidate", "candidate.py"))
spec = importlib.util.spec_from_file_location("cand", CAND)
cand = importlib.util.module_from_spec(spec); spec.loader.exec_module(cand)

DEV = "cuda:0"; S = 65536


def capture(fn, label, warmup=15):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    kernels = []
    def buf_req(): return 8 * 1024 * 1024, 0
    def buf_done(activities):
        for a in activities:
            if a.kind == cupti.ActivityKind.CONCURRENT_KERNEL:
                kernels.append((a.name, a.start, a.end))
            elif a.kind in (cupti.ActivityKind.MEMCPY, cupti.ActivityKind.MEMSET):
                kernels.append((str(a.kind), a.start, a.end))
    for k in (cupti.ActivityKind.CONCURRENT_KERNEL, cupti.ActivityKind.MEMCPY, cupti.ActivityKind.MEMSET):
        cupti.activity_enable(k)
    cupti.activity_register_callbacks(buf_req, partial(buf_done))
    torch.cuda.synchronize()
    fn()
    torch.cuda.synchronize()
    cupti.activity_flush_all(0)
    for k in (cupti.ActivityKind.CONCURRENT_KERNEL, cupti.ActivityKind.MEMCPY, cupti.ActivityKind.MEMSET):
        cupti.activity_disable(k)
    cupti.finalize()
    kernels.sort(key=lambda x: x[1])
    print(f"\n===== {label} : {len(kernels)} device ops (one iteration) =====")
    if not kernels:
        print("  (none captured)"); return
    t0 = kernels[0][1]; prev_end = None
    total = 0.0
    for nm, s, e in kernels:
        dur = (e - s) / 1e3  # ns -> us
        gap = (s - prev_end) / 1e3 if prev_end is not None else 0.0
        total += dur
        short = nm if len(nm) < 70 else nm[:67] + "..."
        print(f"  +{(s-t0)/1e3:7.3f}us  dur={dur:7.3f}us  gap={gap:6.3f}us  {short}")
        prev_end = e
    span = (kernels[-1][2] - kernels[0][1]) / 1e3
    print(f"  span(min_start..max_end) = {span:.3f}us | sum(dur) = {total:.3f}us | idle = {span-total:.3f}us")


def main(M):
    inp = glm52_ops.build_inputs("moe_down", "decode", M, S, DEV, 0)
    x_fp8, w_fp8 = inp["x_fp8"], inp["w_fp8"]
    x_scale, w_scale = inp["x_scale"], inp["w_scale"]
    out, masked_m, expected_m = inp["out"], inp["masked_m"], inp["expected_m"]
    n = w_fp8.shape[1]
    xs, ws = cand._pack_scales(x_scale, w_scale, n)
    capture(lambda: cand.run(inp), f"M={M} run() [pack+gemm]")
    capture(lambda: cand._pack_scales(x_scale, w_scale, n), f"M={M} pack only")
    capture(lambda: deep_gemm.fp8_m_grouped_gemm_nt_masked((x_fp8, xs), (w_fp8, ws), out, masked_m, expected_m, disable_ue8m0_cast=True), f"M={M} gemm only")


if __name__ == "__main__":
    print(f"dev={torch.cuda.get_device_name(0)}")
    for M in (16, 32):
        main(M)
