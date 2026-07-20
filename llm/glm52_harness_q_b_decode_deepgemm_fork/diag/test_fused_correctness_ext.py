#!/usr/bin/env python3
"""Fused vs stock oracle + packed, across M that force BLOCK_M>32 (envelope fix)."""
import sys, glob, os, re
sys.path.insert(0, "/home/qinhaiyan/KDA-Pilot-Exp/llm/scripts/deepgemm_glm52")
sys.path.insert(0, "/home/qinhaiyan/Kernel-Harness/testbench")
import torch
from harness import glm52_ops as ops
from loader import load_dual
stock, fork = load_dual()
from torch.utils.cpp_extension import load as _load_ext
CAND = "/home/qinhaiyan/KDA-Pilot-Exp-worktrees/q-b-deepgemm-fork-hbm35-deepgemm-fork-hbm35-20260719/llm/glm52_harness_q_b_decode_deepgemm_fork/candidate"
pack_scales = _load_ext(name="glm52_qb_decode_fork_scale_pack", sources=[CAND+"/scale_pack.cu"], verbose=False).pack_scales

def cd(x, y): return float(ops.calc_diff(x, y))

JIT = os.environ.get("DG_JIT_CACHE_DIR", "")

def newest_block_m():
    # parse BLOCK_M (10th template arg) from the most recently written 1d1d kernel.cu
    cus = glob.glob(os.path.join(JIT, "cache", "kernel.sm100_fp8_fp4_gemm_1d1d.*", "kernel.cu"))
    if not cus: return "?"
    newest = max(cus, key=os.path.getmtime)
    txt = open(newest).read()
    m = re.search(r"sm100_fp8_fp4_gemm_1d1d_impl<\s*([^>]+)>", txt)
    if not m: return "?"
    args = [a.strip() for a in m.group(1).split(",")]
    # order: MajorA,MajorB,granKA,granKB,kAlign, M,N,K, BLOCK_M,BLOCK_N,BLOCK_K,...
    return f"BLOCK_M={args[8]},BLOCK_N={args[9]}" if len(args) > 9 else "?"

ok_all = True
for M in (16, 32, 64, 128):
    try:
        inp = ops.build_inputs("q_b", "decode", M)
    except Exception as e:
        print(f"M={M}: build_inputs failed ({e}); skipping"); continue
    x_fp8, w_fp8 = inp["x_fp8"], inp["w_fp8"]; xs, ws = inp["x_scale"], inp["w_scale"]
    out_ref = torch.empty_like(inp["out"]); out_ref.fill_(float("nan"))
    stock.fp8_gemm_nt((x_fp8, xs), (w_fp8, ws), out_ref)
    xp, wp = pack_scales(xs, ws)
    out_pk = torch.empty_like(inp["out"]); out_pk.fill_(float("nan"))
    fork.fp8_gemm_nt((x_fp8, xp), (w_fp8, wp), out_pk)
    out_fu = torch.empty_like(inp["out"]); out_fu.fill_(float("nan"))
    fork.fp8_gemm_nt_fused((x_fp8, xs), (w_fp8, ws), out_fu)
    torch.cuda.synchronize()
    d_ref, d_pk = cd(out_fu, out_ref), cd(out_fu, out_pk)
    nan = bool(torch.isnan(out_fu).any())
    bm = newest_block_m()
    ok = (d_ref <= 5e-6) and (not nan)
    ok_all &= ok
    print(f"M={M:4d} [{bm:22s}]: fused_vs_stock={d_ref:.3e} fused_vs_packed={d_pk:.3e} nan={nan} -> {'PASS' if ok else 'FAIL'}")
print("ALL PASS" if ok_all else "SOME FAILED")
sys.exit(0 if ok_all else 1)
