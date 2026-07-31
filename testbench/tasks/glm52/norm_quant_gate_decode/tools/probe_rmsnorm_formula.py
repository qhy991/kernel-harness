#!/usr/bin/env python
"""Which exact expression does sgl_kernel.fused_add_rmsnorm compute?

The residual half is already bit-exact, so the only unknown is the normalized
output. Enumerate the plausible fp32 evaluation orders and eps placements and
report which one reproduces the stock kernel's bf16 output byte-for-byte.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "harness"))
import glm52_ops as ops  # noqa: E402


def main():
    dev = torch.device("cuda:0")
    from sgl_kernel import fused_add_rmsnorm
    M = 16
    inputs = ops.build_inputs("norm_quant_gate", "decode", M, ops.DEFAULT_S, dev,
                              ops.DEFAULT_SEED)
    h0, r0 = inputs["_hidden0"].clone(), inputs["_residual0"].clone()
    eps, K = inputs["eps"], inputs["K"]
    w = inputs["norm_weight"]

    inputs["hidden"].copy_(h0); inputs["residual"].copy_(r0)
    fused_add_rmsnorm(inputs["hidden"], inputs["residual"], w, eps)
    ref_h = inputs["hidden"].clone()
    ref_r = inputs["residual"].clone()

    s_bf = (r0.float() + h0.float()).to(torch.bfloat16)
    print("residual bit-exact from bf16(r+h):", torch.equal(ref_r, s_bf))

    x = s_bf.float()
    wf = w.float()
    ss = (x * x).sum(-1, keepdim=True)
    var = ss / K

    rms_variants = {
        "1/sqrt(ss/K+eps)": 1.0 / torch.sqrt(var + eps),
        "rsqrt(ss/K+eps)": torch.rsqrt(var + eps),
        "1/sqrt(ss/K)+eps_in_var_f64": (1.0 / torch.sqrt(
            (x.double() * x.double()).sum(-1, keepdim=True) / K + eps)).float(),
        "rsqrt(mean_via_torch)": torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps),
    }
    order_variants = {
        "(x*rms)*w": lambda x, rms, wf: (x * rms) * wf,
        "(x*w)*rms": lambda x, rms, wf: (x * wf) * rms,
        "x*(rms*w)": lambda x, rms, wf: x * (rms * wf),
        "bf16(x*rms)*w": lambda x, rms, wf: (x * rms).to(torch.bfloat16).float() * wf,
    }
    best = None
    for rn, rms in rms_variants.items():
        for on, fn in order_variants.items():
            got = fn(x, rms, wf).to(torch.bfloat16)
            n_bad = int((got != ref_h).sum())
            tag = f"{rn:34s} x {on:16s}"
            if n_bad == 0:
                print(f"  *** EXACT  {tag}")
                best = (rn, on)
            else:
                print(f"      {n_bad:7d}/{ref_h.numel()} differ   {tag}")
    print("\nwinner:", best)

    # also confirm the stock kernel really re-reads the bf16 residual (not fp32)
    x_unrounded = r0.float() + h0.float()
    ssu = (x_unrounded * x_unrounded).sum(-1, keepdim=True)
    gotu = (x_unrounded * (1.0 / torch.sqrt(ssu / K + eps)) * wf).to(torch.bfloat16)
    print("if the norm used the UNROUNDED fp32 sum instead:",
          int((gotu != ref_h).sum()), "of", ref_h.numel(), "differ")


if __name__ == "__main__":
    main()
