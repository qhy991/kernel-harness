#!/usr/bin/env python
"""Bit-exactness check: fused norm+quant vs the two stock kernels.

Compares, on the same frozen inputs:
    residual   (gated by the harness)
    x_fp8      (byte-identical?)
    x_scale    (int32 packed ue8m0 — byte-identical?)
    out        (deep_gemm output; calc_diff against the stock chain)

If x_fp8 and x_scale are byte-identical the GEMM output is bit-exact by
construction, which is the only correctness story worth having here.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
TASK = HERE.parent
sys.path.insert(0, str(TASK.parents[2] / "harness"))
import glm52_ops as ops  # noqa: E402


def load(path):
    spec = importlib.util.spec_from_file_location("cand", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    variant = sys.argv[1] if len(sys.argv) > 1 else str(
        TASK / "variants" / "nqg_v1_fused_norm_quant.py")
    mod = load(variant)
    dev = torch.device("cuda:0")
    from sgl_kernel import fused_add_rmsnorm
    from sglang.srt.layers.quantization.fp8_kernel import (
        sglang_per_token_group_quant_fp8)

    ok_all = True
    for M in (16, 32):
        inputs = ops.build_inputs("norm_quant_gate", "decode", M, ops.DEFAULT_S,
                                  dev, ops.DEFAULT_SEED)
        h0, r0 = inputs["_hidden0"].clone(), inputs["_residual0"].clone()

        # stock
        inputs["hidden"].copy_(h0); inputs["residual"].copy_(r0)
        fused_add_rmsnorm(inputs["hidden"], inputs["residual"],
                          inputs["norm_weight"], inputs["eps"])
        ref_res = inputs["residual"].clone()
        ref_hidden = inputs["hidden"].clone()
        ref_q, ref_s = sglang_per_token_group_quant_fp8(
            inputs["hidden"], 128, column_major_scales=True,
            scale_tma_aligned=True, scale_ue8m0=True)
        ref_q, ref_s = ref_q.clone(), ref_s.clone()

        # fused
        inputs["hidden"].copy_(h0); inputs["residual"].copy_(r0)
        got_q, got_s = mod.nqg_fused_norm_quant(
            inputs["hidden"], inputs["residual"], inputs["norm_weight"],
            inputs["eps"])
        got_res = inputs["residual"].clone()

        res_eq = torch.equal(ref_res, got_res)
        q_eq = torch.equal(ref_q.view(torch.uint8), got_q.view(torch.uint8))
        s_eq = torch.equal(ref_s, got_s)
        qdiff = (ref_q.view(torch.uint8).int() - got_q.view(torch.uint8).int())
        nq = int((qdiff != 0).sum())
        ns = int((ref_s != got_s).sum())

        # end-to-end through the harness comparator
        inputs["hidden"].copy_(h0); inputs["residual"].copy_(r0)
        ref_out = ops.reference("norm_quant_gate", "decode", inputs)
        ref_out = tuple(t.clone() for t in ref_out)
        ops.poison(inputs)
        got_out = mod.run(inputs)
        cmp = ops.compare(ref_out, got_out, "norm_quant_gate", "decode", inputs)

        ok = res_eq and q_eq and s_eq and cmp["pass"]
        ok_all &= bool(cmp["pass"])
        print(f"M={M:3d}  residual_bitexact={res_eq}  x_fp8_bitexact={q_eq} "
              f"(mismatched bytes {nq}/{ref_q.numel()})  "
              f"x_scale_bitexact={s_eq} (mismatched {ns}/{ref_s.numel()})")
        print(f"        harness compare: pass={cmp['pass']} "
              f"calc_diff={cmp.get('calc_diff'):.3e} "
              f"(tol {cmp.get('diff_tol'):.1e})  cosine={cmp.get('cosine'):.8f} "
              f"max_rel={cmp.get('max_rel_err'):.3e} "
              f"elemwise_failed={cmp.get('elementwise_failed')}")
        if not cmp["pass"]:
            print(f"        reason: {cmp.get('reason')}")
        # where does the normalized activation differ?
        if not q_eq:
            hd = (ref_hidden.float() - ref_hidden.float()).abs()  # placeholder
            print(f"        note: worst fp8 code delta = {int(qdiff.abs().max())}")
        print(f"        ALL-BITEXACT={ok}")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
