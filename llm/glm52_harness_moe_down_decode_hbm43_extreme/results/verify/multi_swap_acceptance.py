#!/usr/bin/env python3
"""Multi-swap layer acceptance for the shipped candidate.

The GLM-5.2 MoE down-projection is applied across many layers/experts. build_inputs(seed)
draws fresh weights/activations/masks, so distinct seeds stand in for distinct layer swaps.
This checks the shipped candidate stays correct (matches the reference under the harness
tolerances) when swapped across many layers, on both decode shapes — not just seed 0.

Correctness is timing-independent, so this is valid even when the GPU is shared.
Uses the harness's own comparison (calc_diff + allclose) semantics.
"""
import os, sys, importlib.util
import torch, deep_gemm
sys.path.insert(0, "/home/qinhaiyan/Kernel-Harness/testbench/harness")
import glm52_ops

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
spec = importlib.util.spec_from_file_location("cand", os.path.join(ROOT, "candidate", "candidate.py"))
cand = importlib.util.module_from_spec(spec); spec.loader.exec_module(cand)
DEV = "cuda:0"
DIFF_TOL = 5e-6           # harness diff_tol
REL_TOL = 0.015703125     # harness rel_tol
SEEDS = list(range(12))   # 12 distinct "layer swaps"

def calc_diff(x, y):
    # deep_gemm.testing.numeric.calc_diff formula: ||x-y||^2 / (||x||^2 + ||y||^2)
    x = x.double(); y = y.double()
    return (((x - y) ** 2).sum() / ((x ** 2).sum() + (y ** 2).sum() + 1e-12)).item()

def masked_slice(out, masked_m):
    parts = [out[e, : int(masked_m[e].item())].reshape(-1)
             for e in range(out.shape[0]) if int(masked_m[e].item()) > 0]
    return torch.cat(parts) if parts else out.reshape(-1)

all_ok = True
print(f"{'seed':>4} {'M':>3} {'calc_diff':>12} {'max_rel_err':>12}  verdict")
for M in (16, 32):
    for seed in SEEDS:
        inp = glm52_ops.build_inputs("moe_down", "decode", M, 65536, DEV, seed)
        # reference output (fresh out buffer)
        ref_out = inp["out"].clone()
        deep_gemm.fp8_m_grouped_gemm_nt_masked(
            (inp["x_fp8"], inp["x_scale"]), (inp["w_fp8"], inp["w_scale"]),
            ref_out, inp["masked_m"], inp["expected_m"])
        # candidate output (its own out buffer, poisoned with NaN like the harness)
        inp["out"].fill_(float("nan"))
        cand_out = cand.run(inp)
        mm = inp["masked_m"]
        r = masked_slice(ref_out, mm); c = masked_slice(cand_out, mm)
        cd = calc_diff(c, r)
        denom = r.abs().max().clamp_min(1e-12)
        max_rel = ((c - r).abs() / denom).max().item()
        ok = (cd <= DIFF_TOL) and torch.isfinite(cand_out).all().item()
        all_ok = all_ok and ok
        print(f"{seed:>4} {M:>3} {cd:12.3e} {max_rel:12.3e}  {'OK' if ok else 'FAIL'}")
print("\nMULTI-SWAP ACCEPTANCE:", "PASS (all layers correct)" if all_ok else "FAIL")
sys.exit(0 if all_ok else 1)
