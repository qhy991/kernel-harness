#!/usr/bin/env python3
"""Minimal packed-gemm-only runner for NCU, plus a PDL-knob calibration.

Usage:
  MODE=ncu   -> run the packed gemm N times (for `ncu` to attach)
  MODE=pdl   -> measure full-span with pdl OFF vs ON (candidate knob calibration)
"""
from __future__ import annotations
import os, sys, statistics
import torch

sys.path.insert(0, "/home/qinhaiyan/KDA-Pilot-Exp/llm/scripts/deepgemm_glm52")
sys.path.insert(0, "/home/qinhaiyan/Kernel-Harness/testbench")
from harness import glm52_ops as ops
from harness import timing as tb_timing
from loader import load_deep_gemm_experimental

from pathlib import Path
CAND = Path("/home/qinhaiyan/KDA-Pilot-Exp-worktrees/q-b-deepgemm-fork-hbm35-deepgemm-fork-hbm35-20260719/llm/glm52_harness_q_b_decode_deepgemm_fork/candidate")
from torch.utils.cpp_extension import load as _load_ext
_ext = _load_ext(name="glm52_qb_decode_fork_scale_pack",
                 sources=[str(CAND / "scale_pack.cu")], verbose=False)
pack_scales = _ext.pack_scales

fork = load_deep_gemm_experimental()
HBM = 8.0e12


def main():
    torch.cuda.set_device(0)
    mode = os.environ.get("MODE", "ncu")
    M = int(os.environ.get("M", "16"))
    inp = ops.build_inputs("q_b", "decode", M)
    x_fp8, w_fp8, out = inp["x_fp8"], inp["w_fp8"], inp["out"]
    xp, wp = pack_scales(inp["x_scale"], inp["w_scale"])
    _, byts, _ = ops.cost("q_b", "decode", M)

    if mode == "ncu":
        n = int(os.environ.get("N", "6"))
        for _ in range(3):
            fork.fp8_gemm_nt((x_fp8, xp), (w_fp8, wp), out)
        torch.cuda.synchronize()
        for _ in range(n):
            fork.fp8_gemm_nt((x_fp8, xp), (w_fp8, wp), out)
        torch.cuda.synchronize()
        return

    if mode == "pdl":
        def med(fn):
            ts = tb_timing.bench_gpu_time_with_cupti(fn, warmup=20, rep=120, cold_l2_cache=True, device="cuda")
            return statistics.median(sorted(ts)) * 1e3

        def full():
            xp2, wp2 = pack_scales(inp["x_scale"], inp["w_scale"])
            fork.fp8_gemm_nt((x_fp8, xp2), (w_fp8, wp2), out)

        # PDL off
        try: fork.set_pdl(False)
        except Exception as e: print("no set_pdl:", e)
        off = med(full)
        # PDL on
        try: fork.set_pdl(True)
        except Exception as e: print("no set_pdl:", e)
        on = med(full)
        try: fork.set_pdl(False)
        except Exception: pass
        for name, v in (("pdl_off", off), ("pdl_on", on)):
            print(f"M={M} {name}: {v:.3f} us  bw={byts/(v*1e-6*HBM)*100:.2f}%")
        return


if __name__ == "__main__":
    main()
