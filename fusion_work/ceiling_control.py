"""The ceiling control: what is the region worth if norm+quant were FREE?

No kernel beats "not running at all" (memory: "Measure the region ceiling before
building"), so this bounds every possible fusion of the activation-side stage,
including a hypothetical fold into the GEMM prologue.  Three arms, all timed
paired-interleaved against the stock region under graph replay:

  ZERO  : the GEMM alone on an already-quantized activation.  Nothing at all is
          spent on norm+quant.  This is the ceiling for a *3 -> 1* fold.
  FLOOR : a do-nothing kernel, then that same GEMM.  One extra graph node that
          does no work — the ceiling for any *3 -> 2* fusion, i.e. for the
          candidate identity, no matter how good the kernel is.
  CAND  : the real fused kernel, for attribution against those two.

Reported against both denominators (harness reference and production-faithful
packed weight scale) for the same reason measure_region.py reports both.
"""
from __future__ import annotations

import json
import statistics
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
from measure_region import capture, load_candidate, pack_w_scale, combine  # noqa: E402

import deep_gemm  # noqa: E402
from sgl_kernel import fused_add_rmsnorm  # noqa: E402
from sglang.srt.layers.quantization.fp8_kernel import (  # noqa: E402
    sglang_per_token_group_quant_fp8,
)

OP, PHASE = "norm_quant_qkv", "decode"
SERIES, REP = 3, 50


@triton.jit
def _nop(p):
    tl.store(p + tl.program_id(0), 0)


def main():
    cand = load_candidate("cand_fused")
    dev = torch.device("cuda:0")
    nop_p = torch.zeros(8, dtype=torch.int32, device=dev)
    report = {"protocol": f"{SERIES} series x {REP} paired indices, "
                          "worst of {pooled, order_balanced, ab_median, ba_median}",
              "shapes": {}}

    for M in (16, 32):
        inp = ops.build_inputs(OP, PHASE, M, device=dev)
        h, r = inp["hidden"], inp["residual"]
        h0, r0 = inp["_hidden0"], inp["_residual0"]

        def restore():
            h.copy_(h0)
            r.copy_(r0)

        wsp = pack_w_scale(inp["w_scale"], inp["N"], inp["K"])
        restore()
        fused_add_rmsnorm(h, r, inp["norm_weight"], inp["eps"])
        xq, xs = sglang_per_token_group_quant_fp8(
            h, inp["group_size"], column_major_scales=True,
            scale_tma_aligned=True, scale_ue8m0=True)
        xq, xs = xq.clone(), xs.clone()
        restore()

        def mk(ws, mode):
            def fn():
                if mode == "floor":
                    _nop[(1,)](nop_p)
                elif mode == "stock":
                    fused_add_rmsnorm(h, r, inp["norm_weight"], inp["eps"])
                    q, s = sglang_per_token_group_quant_fp8(
                        h, inp["group_size"], column_major_scales=True,
                        scale_tma_aligned=True, scale_ue8m0=True)
                    deep_gemm.fp8_gemm_nt((q, s), (inp["w_fp8"], ws), inp["out"])
                    return
                elif mode == "cand":
                    q, s = cand.fused_norm_quant(h, r, inp["norm_weight"],
                                                 inp["eps"], inp["group_size"])
                    deep_gemm.fp8_gemm_nt((q, s), (inp["w_fp8"], ws), inp["out"])
                    return
                deep_gemm.fp8_gemm_nt((xq, xs), (inp["w_fp8"], ws), inp["out"])
            return fn

        res = {}
        for dname, ws in (("harness_ref", inp["w_scale"]), ("production", wsp)):
            ref1 = capture(mk(ws, "stock"))
            arms = {k: (capture(mk(ws, k)), capture(mk(ws, k)))
                    for k in ("zero", "floor", "cand")}
            ref2 = capture(mk(ws, "stock"))
            d = {}
            for k, (b1, b2) in arms.items():
                series = []
                for i in range(SERIES):
                    fa, fb = ((ref1, b2) if i % 2 == 0 else (ref2, b1))
                    ta, tb, order = graph_ab.paired_cupti_spans(
                        fa.replay, fb.replay, setup=restore, warmup=20, rep=REP)
                    series.append(graph_ab.paired_report(ta, tb, order))
                c = combine(series)
                ref_us = statistics.median([s["a_median_us"] for s in series])
                arm_us = statistics.median([s["b_median_us"] for s in series])
                d[k] = dict(ref_us=ref_us, arm_us=arm_us, combined=c)
                print(f"M={M:3d} {dname:12s} {k:6s}  ref={ref_us:7.3f} "
                      f"arm={arm_us:7.3f}  worst={c['worst_reading']:.4f}x  "
                      f"{c['series_median']}")
            res[dname] = d
            del ref1, ref2, arms
            torch.cuda.empty_cache()
        report["shapes"][M] = res
        torch.cuda.empty_cache()

    dst = Path("/home/qinhaiyan/glm52-fusion-goal-runs/tasks/norm_quant_qkv_decode/"
               "evidence/03_ceiling_control.json")
    dst.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {dst}")


if __name__ == "__main__":
    main()
