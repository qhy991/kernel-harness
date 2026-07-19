"""Verify the fused CUDA pack is byte-identical to DeepGEMM's helper, and that the
candidate produces correct masked output. Run: CUDA_VISIBLE_DEVICES=3 python verify_pack.py
"""
import sys, importlib.util, time
sys.path.insert(0, "/home/qinhaiyan/Kernel-Harness/testbench/harness")
import torch
import deep_gemm
import glm52_ops as ops
from deep_gemm import get_mn_major_tma_aligned_packed_ue8m0_tensor as packt

DEV = "cuda:0"; S = 65536
CAND = "/home/qinhaiyan/KDA-Pilot-Exp-worktrees/moe-up-decode-hbm40-moe-up-decode-hbm40-20260720/llm/glm52_harness_moe_up_proj_decode_hbm40/candidate/candidate.py"
spec = importlib.util.spec_from_file_location("cand", CAND)
cand = importlib.util.module_from_spec(spec); spec.loader.exec_module(cand)
print("fused ext loaded:", cand._pack_scales is not None)

def cuda_time(fn, iters=100):
    for _ in range(10): fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(True); e = torch.cuda.Event(True)
    s.record()
    for _ in range(iters): fn()
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e)/iters*1e3  # us

for M in (16, 32):
    print(f"\n===== M={M} =====")
    inp = ops.build_inputs("moe_up", "decode", M, S, DEV, 0)
    xs, ws = inp["x_scale"], inp["w_scale"]

    # library reference pack (N-expanded)
    n = ws.shape[1]*128
    rob = torch.arange(n, device=ws.device)//128
    xp_lib = packt(xs); wp_lib = packt(ws.index_select(-2, rob))
    # fused pack
    xp_f, wp_f = cand._pack_scales(xs, ws)
    print(f"  xp shape lib{tuple(xp_lib.shape)} strides{xp_lib.stride()} | fused{tuple(xp_f.shape)} strides{xp_f.stride()}")
    print(f"  wp shape lib{tuple(wp_lib.shape)} strides{wp_lib.stride()} | fused{tuple(wp_f.shape)} strides{wp_f.stride()}")
    print(f"  BYTE-IDENTICAL: xp={torch.equal(xp_f, xp_lib)}  wp={torch.equal(wp_f, wp_lib)}")

    # candidate correctness vs reference
    ref = torch.empty_like(inp["out"])
    deep_gemm.fp8_m_grouped_gemm_nt_masked((inp["x_fp8"],xs),(inp["w_fp8"],ws), ref, inp["masked_m"], inp["expected_m"])
    inp["out"].fill_(float("nan"))
    o = cand.run(inp)
    c = ops.prepare(o, "masked_grouped", inp); r = ops.prepare(ref, "masked_grouped", inp)
    cd = ops.calc_diff(c, r)
    print(f"  candidate calc_diff={cd:.3e}  masked_nan={torch.isnan(c).any().item()}  {'PASS' if cd<=5e-6 else 'FAIL'}")

    # fused pack-only timing (single launch)
    print(f"  fused pack-only (single launch) = {cuda_time(lambda: cand._pack_scales(xs, ws)):.2f}us")
