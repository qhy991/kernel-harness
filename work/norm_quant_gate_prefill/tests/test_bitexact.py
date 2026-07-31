"""Pin the fused kernel to the stock pair BIT-FOR-BIT, and pin DIV_MODE.

Tolerance-based agreement is not enough here.  The quantizer turns a last-ulp
difference in `rms_rcp` into a discrete event: a group whose amax sits near a
power-of-two boundary flips its whole UE8M0 exponent, requantizing 128 elements
against a 2x-different scale.  That is rare but it scales with M*K/128 groups,
and it is invisible to a mean-error check until it isn't.  So this test compares
the raw bytes of all three intermediate products (residual, x_fp8, packed
x_scale), and reports the first div_mode that reproduces them exactly.

Run:  CUDA_VISIBLE_DEVICES=3 .venv/bin/python work/.../tests/test_bitexact.py
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import torch

_REPO = Path(__file__).resolve().parents[3]
_HARNESS = _REPO / "testbench" / "harness"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ops = _load("_tb_glm52_ops", _HARNESS / "glm52_ops.py")


def raw(t: torch.Tensor) -> torch.Tensor:
    """Contiguous byte view, so fp8 / int32 / bf16 all compare as bytes."""
    return t.contiguous().view(torch.uint8) if t.dtype != torch.uint8 else t.contiguous()


def stock_intermediates(inputs):
    from sgl_kernel import fused_add_rmsnorm
    from sglang.srt.layers.quantization.fp8_kernel import (
        sglang_per_token_group_quant_fp8)
    h = inputs["_hidden0"].clone()
    r = inputs["_residual0"].clone()
    fused_add_rmsnorm(h, r, inputs["norm_weight"], inputs["eps"])
    xq, xs = sglang_per_token_group_quant_fp8(
        h, 128, column_major_scales=True, scale_tma_aligned=True, scale_ue8m0=True)
    return r, xq, xs, h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default=str(
        Path(__file__).resolve().parents[1] / "variants" / "gate_v1_fusednq"))
    ap.add_argument("--M", type=int, nargs="*", default=[1024, 2048, 4096])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    dev = torch.device(args.device)
    torch.cuda.set_device(dev)

    report = {"variant": args.variant, "per_shape": []}
    chosen = None
    for M in args.M:
        inputs = ops.build_inputs("norm_quant_gate", "prefill", M, 65536, dev, 0)
        r_ref, xq_ref, xs_ref, h_ref = stock_intermediates(inputs)

        modes = {}
        for div_mode, acc_mode in ((0, 0),):
            for k in list(sys.modules):
                if k.startswith("cand_bitexact"):
                    del sys.modules[k]
            spec = importlib.util.spec_from_file_location(
                f"cand_bitexact_{div_mode}{acc_mode}_{M}", Path(args.variant) / "candidate.py")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)

            h = inputs["_hidden0"].clone()
            r = inputs["_residual0"].clone()
            xq, xs = mod._alloc_quant_outputs(M, h.shape[1], dev)
            mod._ext.fused_add_rmsnorm_quant_ue8m0(
                h, r, inputs["norm_weight"], xq, xs, inputs["eps"],
                mod.ROWS_PER_BLOCK, mod.SMEM_STAGE)
            torch.cuda.synchronize()

            eq_res = torch.equal(raw(r), raw(r_ref))
            eq_q = torch.equal(raw(xq), raw(xq_ref))
            # x_scale is a strided view over a padded buffer; compare the live slice
            eq_s = torch.equal(raw(xs.contiguous()), raw(xs_ref.contiguous()))
            nbad_q = int((raw(xq) != raw(xq_ref)).sum())
            nbad_s = int((raw(xs.contiguous()) != raw(xs_ref.contiguous())).sum())
            modes[(div_mode, acc_mode)] = {
                "residual_bitexact": eq_res, "x_fp8_bitexact": eq_q,
                "x_scale_bitexact": eq_s,
                "x_fp8_bytes_differing": nbad_q,
                "x_scale_bytes_differing": nbad_s,
                "all_bitexact": bool(eq_res and eq_q and eq_s),
            }
        ok = [list(m) for m, v in modes.items() if v["all_bitexact"]]
        if chosen is None and ok:
            chosen = ok[0]
        report["per_shape"].append(
            {"M": M, "modes": {f"div{d}_acc{a}": v for (d, a), v in modes.items()},
             "bitexact_modes": ok})
        print(f"M={M}:")
        for (d, a), v in modes.items():
            print(f"   div={d} acc={a}: residual={v['residual_bitexact']} "
                  f"x_fp8={v['x_fp8_bitexact']}({v['x_fp8_bytes_differing']} bytes) "
                  f"x_scale={v['x_scale_bitexact']}({v['x_scale_bytes_differing']})")

    report["chosen_div_mode"] = chosen
    all_ok = (all(chosen in s["bitexact_modes"] for s in report["per_shape"])
              if chosen is not None else False)
    report["pass"] = bool(all_ok)
    print(f"\nchosen div_mode = {chosen}   PASS = {all_ok}")
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
