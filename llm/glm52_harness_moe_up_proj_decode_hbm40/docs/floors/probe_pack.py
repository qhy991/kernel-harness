"""Standalone correctness+timing probe for moe_up masked-grouped packed-UE8M0 path.

Determines whether the masked-grouped GEMM wants block-level packed weight scale
(8,16,12) or an N-row-expanded one (8,2048,12), and gets rough pack/gemm timing.
Run: CUDA_VISIBLE_DEVICES=3 python probe_pack.py
"""
import sys, time
sys.path.insert(0, "/home/qinhaiyan/Kernel-Harness/testbench/harness")
import torch
import deep_gemm
import glm52_ops as ops
from deep_gemm import get_mn_major_tma_aligned_packed_ue8m0_tensor as packt

DEV = "cuda:0"
S = 65536

def calc_diff_masked(cand_out, inputs):
    ref = inputs["_ref_out"]
    c = ops.prepare(cand_out, "masked_grouped", inputs)
    r = ops.prepare(ref, "masked_grouped", inputs)
    return ops.calc_diff(c, r)

def timed(fn, iters=50):
    for _ in range(5): fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6  # us

for M in (16, 32):
    print(f"\n========== M={M} ==========")
    inputs = ops.build_inputs("moe_up", "decode", M, S, DEV, 0)
    x_fp8, w_fp8 = inputs["x_fp8"], inputs["w_fp8"]
    x_scale, w_scale = inputs["x_scale"], inputs["w_scale"]
    masked_m, expected_m = inputs["masked_m"], inputs["expected_m"]
    print(f"x_scale {tuple(x_scale.shape)} {x_scale.dtype}, w_scale {tuple(w_scale.shape)} {w_scale.dtype}")
    print(f"masked_m={masked_m.tolist()} expected_m={expected_m}")

    # Reference (writes into inputs['out'])
    ref_out = torch.empty_like(inputs["out"])
    deep_gemm.fp8_m_grouped_gemm_nt_masked((x_fp8, x_scale), (w_fp8, w_scale),
                                           ref_out, masked_m, expected_m)
    inputs["_ref_out"] = ref_out

    # ---- Packed layouts ----
    xp = packt(x_scale)
    print(f"packed x_scale -> {tuple(xp.shape)} {xp.dtype}")

    # Variant A: block-level weight scale (no expansion)
    wpA = packt(w_scale)
    print(f"[A] packed w_scale(block) -> {tuple(wpA.shape)} {wpA.dtype}")
    # Variant B: N-row expanded then packed
    N = w_scale.shape[1] * 128
    row_of_block = torch.arange(N, device=w_scale.device) // 128
    w_scale_exp = w_scale.index_select(-2, row_of_block)  # (8, 2048, 48)
    wpB = packt(w_scale_exp)
    print(f"[B] packed w_scale(N-expanded) -> {tuple(wpB.shape)} {wpB.dtype}")

    for name, wp in (("A-block", wpA), ("B-Nexpanded", wpB)):
        out = torch.empty_like(inputs["out"]); out.fill_(float("nan"))
        try:
            deep_gemm.fp8_m_grouped_gemm_nt_masked((x_fp8, xp), (w_fp8, wp),
                                                   out, masked_m, expected_m,
                                                   disable_ue8m0_cast=True)
            cd = calc_diff_masked(out, inputs)
            has_nan = torch.isnan(ops.prepare(out, "masked_grouped", inputs)).any().item()
            print(f"    variant {name:12s}: calc_diff={cd:.3e}  masked_has_nan={has_nan}  {'PASS' if cd<=5e-6 and not has_nan else 'FAIL'}")
        except Exception as e:
            print(f"    variant {name:12s}: EXCEPTION {type(e).__name__}: {e}")

    # rough timing of the CORRECT variant (B: N-row expanded weight scale)
    def gemm_only():
        deep_gemm.fp8_m_grouped_gemm_nt_masked((x_fp8, xp), (w_fp8, wpB),
                                               inputs["out"], masked_m, expected_m,
                                               disable_ue8m0_cast=True)
    def pack_only_lib():
        packt(x_scale); packt(w_scale.index_select(-2, row_of_block))
    def e2e_lib():
        a = packt(x_scale)
        b = packt(w_scale.index_select(-2, row_of_block))
        deep_gemm.fp8_m_grouped_gemm_nt_masked((x_fp8, a), (w_fp8, b),
                                               inputs["out"], masked_m, expected_m,
                                               disable_ue8m0_cast=True)
    def ref_default():
        deep_gemm.fp8_m_grouped_gemm_nt_masked((x_fp8, x_scale), (w_fp8, w_scale),
                                               inputs["out"], masked_m, expected_m)
    print(f"    rough(perf_counter) ref_default={timed(ref_default):.2f}us  gemm_only(packed)={timed(gemm_only):.2f}us  pack_only(lib,multi-launch)={timed(pack_only_lib):.2f}us  e2e_lib={timed(e2e_lib):.2f}us")
