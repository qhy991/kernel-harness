"""Correctness probe for the fused norm+quant kernel, at the *intermediate* level.

The task gate only sees the GEMM output, which averages 6144 products and would
hide a systematic fp8 bug behind a plausible-looking calc_diff. So check the
three intermediates the stock pair produces — residual, x_fp8, packed scales —
against the fused kernel directly, and report exact-match fractions.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

from fused_nq import fused_add_rmsnorm_quant, make_scale_buffers  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ops = _load("_glm52_ops", REPO / "testbench/harness/glm52_ops.py")

from sgl_kernel import fused_add_rmsnorm  # noqa: E402
from sglang.srt.layers.quantization.fp8_kernel import (  # noqa: E402
    sglang_per_token_group_quant_fp8)
import deep_gemm  # noqa: E402

device = torch.device("cuda:0")

for M in (1024, 2048, 4096):
    inputs = ops.build_inputs("norm_quant_qkv", "prefill", M, ops.DEFAULT_S, device, 0)
    K = inputs["K"]
    h0, r0 = inputs["_hidden0"], inputs["_residual0"]
    w, eps, gsz = inputs["norm_weight"], inputs["eps"], inputs["group_size"]

    # ── stock ──
    h_ref, r_ref = h0.clone(), r0.clone()
    fused_add_rmsnorm(h_ref, r_ref, w, eps)
    q_ref, s_ref = sglang_per_token_group_quant_fp8(
        h_ref, gsz, column_major_scales=True, scale_tma_aligned=True, scale_ue8m0=True)

    # ── fused ──
    h_c, r_c = h0.clone(), r0.clone()
    q_c = torch.empty((M, K), device=device, dtype=torch.float8_e4m3fn)
    s_base, s_view = make_scale_buffers(M, K, device)
    fused_add_rmsnorm_quant(h_c, r_c, w, eps, q_c, s_base, s_view)
    torch.cuda.synchronize()

    n = M * K
    res_eq = (r_c.view(torch.int16) == r_ref.view(torch.int16)).sum().item()
    q_eq = (q_c.view(torch.int8) == q_ref.view(torch.int8)).sum().item()
    s_eq = (s_view.contiguous() == s_ref.contiguous()).sum().item()
    ns = s_view.numel()

    # dequantised activation error, the quantity the GEMM actually consumes
    def deq(q, s):
        e = (s.contiguous().view(torch.uint8).reshape(M, -1, 4)
             .permute(0, 2, 1).reshape(M, -1)[:, : K // 128].to(torch.int32))
        sc = torch.exp2((e - 127).float())
        return q.float().reshape(M, K // 128, 128) * sc[:, :, None]

    a_ref, a_c = deq(q_ref, s_ref), deq(q_c, s_view)
    rel = (a_c - a_ref).norm() / a_ref.norm()

    # ── end-to-end through the real GEMM ──
    out_ref = torch.empty(M, inputs["N"], dtype=torch.bfloat16, device=device)
    out_c = torch.empty_like(out_ref)
    deep_gemm.fp8_gemm_nt((q_ref, s_ref), (inputs["w_fp8"], inputs["w_scale"]), out_ref)
    deep_gemm.fp8_gemm_nt((q_c, s_view), (inputs["w_fp8"], inputs["w_scale"]), out_c)
    torch.cuda.synchronize()

    cd_out = ops.calc_diff(out_c, out_ref)
    cd_pair = ops.calc_diff(torch.cat([out_c.reshape(-1).float(), r_c.reshape(-1).float()]),
                            torch.cat([out_ref.reshape(-1).float(), r_ref.reshape(-1).float()]))
    print(f"M={M:5d}  residual bitexact {100*res_eq/n:7.4f}%   "
          f"x_fp8 bitexact {100*q_eq/n:7.4f}%   scales bitexact {100*s_eq/ns:7.3f}%")
    print(f"         dequant act rel-L2 {rel:.3e}   calc_diff(out) {cd_out:.3e}   "
          f"calc_diff(out+resid) {cd_pair:.3e}   tol {ops.DIFF_TOL:.1e}   "
          f"{'PASS' if cd_pair <= ops.DIFF_TOL else 'FAIL'}")
