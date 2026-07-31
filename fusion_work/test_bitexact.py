"""Correctness test for the fused norm+quant kernel — bitwise, not just tolerant.

The tolerance budget is tighter than it looks: calc_diff <= 5e-6 on the
concatenated (out, residual) means an RMS relative error of ~3.2e-3 on the GEMM
output, and one fp8-e4m3 ulp is ~6% on the element that carries it, so at
K=6144 only ~0.3% of activation elements may differ by a single ulp.  Rather
than budget that, the kernel is written to reproduce the stock arithmetic
exactly, and this test asserts it: residual, x_fp8 and the packed x_scale must
be bit-identical to what the two stock kernels produce.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "testbench"))
sys.path.insert(0, str(HERE / "cand_fused"))

from harness import glm52_ops as ops  # noqa: E402
from sgl_kernel import fused_add_rmsnorm  # noqa: E402
from sglang.srt.layers.quantization.fp8_kernel import (  # noqa: E402
    sglang_per_token_group_quant_fp8,
)
import candidate as cand  # noqa: E402

OP, PHASE = "norm_quant_qkv", "decode"


def main():
    dev = torch.device("cuda:0")
    ok_all = True
    for M in (16, 32):
        inp = ops.build_inputs(OP, PHASE, M, device=dev)
        h, r = inp["hidden"], inp["residual"]
        h0, r0 = inp["_hidden0"], inp["_residual0"]

        # ---- stock ----
        h.copy_(h0); r.copy_(r0)
        fused_add_rmsnorm(h, r, inp["norm_weight"], inp["eps"])
        s_hidden, s_res = h.clone(), r.clone()
        s_q, s_s = sglang_per_token_group_quant_fp8(
            h, inp["group_size"], column_major_scales=True,
            scale_tma_aligned=True, scale_ue8m0=True)
        s_q, s_s = s_q.clone(), s_s.clone()

        # ---- fused ----
        h.copy_(h0); r.copy_(r0)
        c_q, c_s = cand.fused_norm_quant(h, r, inp["norm_weight"], inp["eps"],
                                         inp["group_size"])

        res_eq = torch.equal(r, s_res)
        q_eq = torch.equal(c_q.view(torch.uint8), s_q.view(torch.uint8))
        s_eq = torch.equal(c_s.contiguous(), s_s.contiguous())
        nq = int((c_q.view(torch.uint8) != s_q.view(torch.uint8)).sum())
        ns = int((c_s.contiguous() != s_s.contiguous()).sum())
        nr = int((r != s_res).sum())
        print(f"M={M}: residual bit-equal={res_eq} (diff {nr}/{r.numel()})  "
              f"x_fp8 bit-equal={q_eq} (diff {nq}/{c_q.numel()})  "
              f"x_scale bit-equal={s_eq} (diff {ns}/{c_s.numel()})")

        # ---- end-to-end through the harness's own comparator ----
        h.copy_(h0); r.copy_(r0)
        ref = ops.reference(OP, PHASE, inp)
        ref = tuple(t.clone() for t in ref)
        ops.poison(inp)
        got = cand.run(inp)
        cmp = ops.compare(ref, got, OP, PHASE, inp)
        print(f"      harness compare: pass={cmp['pass']} calc_diff={cmp['calc_diff']:.3e} "
              f"max_rel={cmp.get('max_rel_err')} cosine={cmp.get('cosine')}")
        ok_all &= bool(cmp["pass"]) and res_eq and q_eq and s_eq
    print("\nALL BIT-EXACT AND CORRECT" if ok_all else "\nMISMATCH — see above")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
