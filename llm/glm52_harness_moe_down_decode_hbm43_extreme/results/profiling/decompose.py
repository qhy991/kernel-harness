#!/usr/bin/env python3
"""Timing-decomposition ladder using the HARNESS's own CUPTI cold-L2 device-kernel
span timer (testbench.harness.timing.bench_gpu_time_with_cupti), so numbers are
directly comparable to run.sh. DIAGNOSTIC ONLY — does not touch harness or candidate.

Ladder per shape:
  e2e     : seed run()                              (pack + masked DeepGEMM, disable_ue8m0_cast=True)
  gemm    : masked DeepGEMM on pre-packed scales    (the GEMM floor)
  pack    : the Triton _pack_scales alone
  ref     : masked DeepGEMM, disable_ue8m0_cast=False (library rebuilds the layout)
Span identity (harness metric): span(e2e) ~= max(end)-min(start) over {pack kernels, gemm kernels}.
"""
import os, sys, statistics, importlib.util
import torch, deep_gemm

sys.path.insert(0, "/home/qinhaiyan/Kernel-Harness/testbench/harness")
import glm52_ops
import timing as tbtiming

CAND = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "candidate", "candidate.py"))
spec = importlib.util.spec_from_file_location("cand", CAND)
cand = importlib.util.module_from_spec(spec); spec.loader.exec_module(cand)

DEV = "cuda:0"
S = 65536
REP = 60
WARMUP = 15
BYTES = {16: 102531072.0, 32: 104374272.0}
CEIL43 = {16: 29.806, 32: 30.342}
print("HAVE_CUPTI:", tbtiming._HAVE_CUPTI)


def med_us(fn):
    ms = tbtiming.bench_gpu_time_with_cupti(fn, warmup=WARMUP, rep=REP, cold_l2_cache=True, device=DEV)
    return statistics.median(ms) * 1000.0, min(ms) * 1000.0


def bench_shape(M):
    inp = glm52_ops.build_inputs("moe_down", "decode", M, S, DEV, 0)
    x_fp8, w_fp8 = inp["x_fp8"], inp["w_fp8"]
    x_scale, w_scale = inp["x_scale"], inp["w_scale"]
    out, masked_m, expected_m = inp["out"], inp["masked_m"], inp["expected_m"]
    n = w_fp8.shape[1]
    xs, ws = cand._pack_scales(x_scale, w_scale, n)

    fns = {
        "e2e ": lambda: cand.run(inp),
        "gemm": lambda: deep_gemm.fp8_m_grouped_gemm_nt_masked((x_fp8, xs), (w_fp8, ws), out, masked_m, expected_m, disable_ue8m0_cast=True),
        "pack": lambda: cand._pack_scales(x_scale, w_scale, n),
        "ref ": lambda: deep_gemm.fp8_m_grouped_gemm_nt_masked((x_fp8, inp["x_scale"]), (w_fp8, inp["w_scale"]), out, masked_m, expected_m),
    }
    res = {k: med_us(f) for k, f in fns.items()}

    def hbm(us): return 100.0 * BYTES[M] / (us * 1e-6) / 8.0e12
    print(f"\n===== M={M}  (43%<= {CEIL43[M]:.3f}us, 44%<= {BYTES[M]/(0.44*8e12)*1e6:.3f}us) =====")
    for k in ("e2e ", "gemm", "pack", "ref "):
        med, mn = res[k]
        extra = f" HBM={hbm(med):5.2f}%" if k in ("e2e ", "gemm", "ref ") else ""
        print(f"  {k}: median={med:7.3f}us (min {mn:6.3f}){extra}")
    e2e, gemm, pack = res["e2e "][0], res["gemm"][0], res["pack"][0]
    print(f"  --- decomposition (device span) ---")
    print(f"  pack + gemm            = {pack+gemm:7.3f}us")
    print(f"  e2e - (pack+gemm)      = {e2e-(pack+gemm):7.3f}us   (inter-kernel device-idle gap counted by the harness span)")
    print(f"  headroom to 43%: e2e {e2e:.3f} -> need <= {CEIL43[M]:.3f}  => cut {e2e-CEIL43[M]:.3f}us")
    print(f"  if gemm floor {gemm:.3f} is fixed: pack budget for 43% = {CEIL43[M]-gemm:.3f}us (now pack+gap = {e2e-gemm:.3f}us)")
    return res


if __name__ == "__main__":
    print(f"torch {torch.__version__}  deep_gemm {getattr(deep_gemm,'__version__','?')}  dev={torch.cuda.get_device_name(0)}")
    for M in (16, 32):
        bench_shape(M)
