#!/usr/bin/env python3
"""Correctness: fused-pack fork GEMM vs stock oracle (and vs packed fork)."""
import sys, os
sys.path.insert(0, "/home/qinhaiyan/KDA-Pilot-Exp/llm/scripts/deepgemm_glm52")
sys.path.insert(0, "/home/qinhaiyan/Kernel-Harness/testbench")
import torch
from harness import glm52_ops as ops
from loader import load_dual

stock, fork = load_dual()

# candidate's exact pack (for the packed reference path)
from torch.utils.cpp_extension import load as _load_ext
CAND = "/home/qinhaiyan/KDA-Pilot-Exp-worktrees/q-b-deepgemm-fork-hbm35-deepgemm-fork-hbm35-20260719/llm/glm52_harness_q_b_decode_deepgemm_fork/candidate"
_ext = _load_ext(name="glm52_qb_decode_fork_scale_pack", sources=[CAND+"/scale_pack.cu"], verbose=False)
pack_scales = _ext.pack_scales


def cd(x, y):
    return float(ops.calc_diff(x, y))


for M in (16, 32):
    inp = ops.build_inputs("q_b", "decode", M)
    x_fp8, w_fp8 = inp["x_fp8"], inp["w_fp8"]
    xs, ws = inp["x_scale"], inp["w_scale"]

    out_ref = torch.empty_like(inp["out"]); out_ref.fill_(float("nan"))
    stock.fp8_gemm_nt((x_fp8, xs), (w_fp8, ws), out_ref)

    # packed fork (current candidate mechanism)
    xp, wp = pack_scales(xs, ws)
    out_pk = torch.empty_like(inp["out"]); out_pk.fill_(float("nan"))
    fork.fp8_gemm_nt((x_fp8, xp), (w_fp8, wp), out_pk)

    # fused fork (NEW mechanism): raw f32 scales
    out_fu = torch.empty_like(inp["out"]); out_fu.fill_(float("nan"))
    fork.fp8_gemm_nt_fused((x_fp8, xs), (w_fp8, ws), out_fu)
    torch.cuda.synchronize()

    d_fu_ref = cd(out_fu, out_ref)
    d_fu_pk = cd(out_fu, out_pk)
    eq = bool(torch.equal(out_fu, out_pk))
    nan = bool(torch.isnan(out_fu).any())
    print(f"M={M}: fused_vs_stock calc_diff={d_fu_ref:.3e}  fused_vs_packed calc_diff={d_fu_pk:.3e}  "
          f"biteq_packed={eq}  fused_has_nan={nan}")
    ok = (d_fu_ref <= 5e-6) and (not nan)
    print(f"   -> {'PASS' if ok else 'FAIL'}")
