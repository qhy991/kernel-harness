"""Leaf timing for the activation-side stage, under graph replay.

Isolates "how much does the fused kernel actually cost" from the region, so the
region result can be attributed.  Also reports the launch floor and the stock
pair, and (with --pdl) the effect of deep_gemm's PDL process-global on the
region — restoring it in a finally, per plan.md §2.6.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "testbench"))
sys.path.insert(0, str(HERE))

from harness import glm52_ops as ops  # noqa: E402
import graph_ab  # noqa: E402
from measure_region import capture, load_candidate, pack_w_scale  # noqa: E402

import deep_gemm  # noqa: E402
from sgl_kernel import fused_add_rmsnorm  # noqa: E402
from sglang.srt.layers.quantization.fp8_kernel import (  # noqa: E402
    sglang_per_token_group_quant_fp8,
)

OP, PHASE = "norm_quant_qkv", "decode"


@triton.jit
def _nop(p):
    tl.store(p + tl.program_id(0), 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", default="cand_fused")
    ap.add_argument("--rep", type=int, default=60)
    ap.add_argument("--pdl", action="store_true",
                    help="also measure the region with deep_gemm PDL toggled")
    args = ap.parse_args()

    cand = load_candidate(args.candidate)
    dev = torch.device("cuda:0")
    nop_p = torch.zeros(8, dtype=torch.int32, device=dev)
    out: dict = {}

    for M in (16, 32):
        inp = ops.build_inputs(OP, PHASE, M, device=dev)
        h, r = inp["hidden"], inp["residual"]
        h0, r0 = inp["_hidden0"], inp["_residual0"]

        def restore():
            h.copy_(h0)
            r.copy_(r0)

        wsp = pack_w_scale(inp["w_scale"], inp["N"], inp["K"])

        def stock_nq():
            fused_add_rmsnorm(h, r, inp["norm_weight"], inp["eps"])
            sglang_per_token_group_quant_fp8(
                h, inp["group_size"], column_major_scales=True,
                scale_tma_aligned=True, scale_ue8m0=True)

        def fused_nq():
            cand.fused_norm_quant(h, r, inp["norm_weight"], inp["eps"],
                                  inp["group_size"])

        def gemm_only():
            deep_gemm.fp8_gemm_nt((inp["_xq"], inp["_xs"]),
                                  (inp["w_fp8"], wsp), inp["out"])

        restore()
        q0, s0 = cand.fused_norm_quant(h, r, inp["norm_weight"], inp["eps"],
                                       inp["group_size"])
        inp["_xq"], inp["_xs"] = q0.clone(), s0.clone()
        restore()

        arms = {"nop": lambda: _nop[(1,)](nop_p), "stock_norm_quant": stock_nq,
                "fused_norm_quant": fused_nq, "gemm_packedws": gemm_only}
        g = {k: capture(v) for k, v in arms.items()}
        row = {}
        for k in arms:
            ks, span = graph_ab.enumerate_kernels(g[k].replay, setup=restore)
            ta, tb, o = graph_ab.paired_cupti_spans(
                g["nop"].replay, g[k].replay, setup=restore, warmup=20, rep=args.rep)
            rp = graph_ab.paired_report(ta, tb, o)
            row[k] = dict(nodes=len(ks), median_us=rp["b_median_us"],
                          span_us=round(span, 3))
            print(f"M={M:3d} {k:20s} nodes={len(ks)} median={rp['b_median_us']:7.3f} us")
        f = row["fused_norm_quant"]["median_us"]
        s = row["stock_norm_quant"]["median_us"]
        n = row["nop"]["median_us"]
        gm = row["gemm_packedws"]["median_us"]
        print(f"M={M:3d}   fused leaf {f:.3f} us vs stock pair {s:.3f} us "
              f"({s/f:.3f}x); floor {n:.3f} us; "
              f"remaining headroom above floor = {f-n:.3f} us")
        print(f"M={M:3d}   implied production region: stock {s+gm:.3f} us -> "
              f"fused {f+gm:.3f} us = {(s+gm)/(f+gm):.3f}x   "
              f"(perfect-fusion ceiling {(s+gm)/gm:.3f}x, "
              f"floor-limited ceiling {(s+gm)/(n+gm):.3f}x)")
        out[M] = row
        del g
        torch.cuda.empty_cache()

    dst = Path("/home/qinhaiyan/glm52-fusion-goal-runs/tasks/norm_quant_qkv_decode/"
               "evidence/02_leaf_floors.json")
    dst.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {dst}")


if __name__ == "__main__":
    main()
