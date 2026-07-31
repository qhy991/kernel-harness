"""Null test: does the A/B protocol itself have a bias?

A sibling run recorded that giving each captured graph its own private memory
pool moved a stock-vs-stock null by 6% (memory:
"Paired graph A/B needs one shared graph pool").  Every capture in this task's
measurements used a private pool, so that warning has to be discharged before
the numbers are trusted: a 6% placement bias would swamp the 1.10-1.18x results.

Three arms, all with the same capture-order-balanced A,B,B,A plan:
  null_private : stock vs stock, private pools   <- the protocol actually used
  null_shared  : stock vs stock, one shared pool
  cand_shared  : candidate vs stock, one shared pool  <- does the verdict move?
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "testbench"))
sys.path.insert(0, str(HERE))

from harness import glm52_ops as ops  # noqa: E402
import graph_ab  # noqa: E402
from measure_region import capture, load_candidate, pack_w_scale, combine  # noqa: E402

import deep_gemm  # noqa: E402
from sgl_kernel import fused_add_rmsnorm  # noqa: E402
from sglang.srt.layers.quantization.fp8_kernel import (  # noqa: E402
    sglang_per_token_group_quant_fp8,
)

OP, PHASE = "norm_quant_qkv", "decode"
SERIES, REP = 3, 50


def main():
    cand = load_candidate("cand_fused")
    dev = torch.device("cuda:0")
    report = {"shapes": {}}

    for M in (16, 32):
        inp = ops.build_inputs(OP, PHASE, M, device=dev)
        h, r = inp["hidden"], inp["residual"]
        h0, r0 = inp["_hidden0"], inp["_residual0"]

        def restore():
            h.copy_(h0)
            r.copy_(r0)

        wsp = pack_w_scale(inp["w_scale"], inp["N"], inp["K"])

        def stock(ws):
            def fn():
                fused_add_rmsnorm(h, r, inp["norm_weight"], inp["eps"])
                q, s = sglang_per_token_group_quant_fp8(
                    h, inp["group_size"], column_major_scales=True,
                    scale_tma_aligned=True, scale_ue8m0=True)
                deep_gemm.fp8_gemm_nt((q, s), (inp["w_fp8"], ws), inp["out"])
            return fn

        def candf(ws):
            return lambda: cand.run_with_w_scale(inp, ws)

        shape = {}
        for dname, ws in (("harness_ref", inp["w_scale"]), ("production", wsp)):
            per = {}
            for label, mkb, shared in (("null_private", stock, False),
                                       ("null_shared", stock, True),
                                       ("cand_shared", candf, True)):
                pool = None
                a1 = capture(stock(ws))
                if shared:
                    pool = a1.pool()
                b1 = capture(mkb(ws), pool=pool) if shared else capture(mkb(ws))
                b2 = capture(mkb(ws), pool=pool) if shared else capture(mkb(ws))
                a2 = capture(stock(ws), pool=pool) if shared else capture(stock(ws))
                series = []
                for i in range(SERIES):
                    fa, fb = ((a1, b2) if i % 2 == 0 else (a2, b1))
                    ta, tb, order = graph_ab.paired_cupti_spans(
                        fa.replay, fb.replay, setup=restore, warmup=20, rep=REP)
                    series.append(graph_ab.paired_report(ta, tb, order))
                c = combine(series)
                per[label] = dict(
                    combined=c,
                    a_us=statistics.median([s["a_median_us"] for s in series]),
                    b_us=statistics.median([s["b_median_us"] for s in series]))
                print(f"M={M:3d} {dname:12s} {label:13s} "
                      f"A={per[label]['a_us']:7.3f} B={per[label]['b_us']:7.3f} "
                      f"worst={c['worst_reading']:.4f}x  {c['series_median']}")
                del a1, b1, b2, a2
                torch.cuda.empty_cache()
            shape[dname] = per
        report["shapes"][M] = shape

    dst = Path("/home/qinhaiyan/glm52-fusion-goal-runs/tasks/norm_quant_qkv_decode/"
               "evidence/09_null_and_pool_check.json")
    dst.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {dst}")


if __name__ == "__main__":
    main()
