"""Final region A/B, with the arm-position bias cancelled.

09_null_and_pool_check.json showed a stock-vs-stock null of ~1.011 on the
production denominator: whichever function is measured in the B position comes
out ~1.1% faster, whether or not the graphs share a memory pool.  That is a
systematic of the harness, not of the kernel, and 1.1% is material against a
1.15x gate.

So each verdict here is measured twice with the arms swapped —
  fwd: A=stock, B=candidate   -> ratio r1 = stock/cand
  rev: A=candidate, B=stock   -> ratio r2 = cand/stock
— and combined as sqrt(r1 / r2), in which any multiplicative B-position bias
cancels exactly.  The null is re-measured alongside under the identical
structure, and the null-corrected ratio r1/null is reported too; the verdict is
the WORST of the two corrections, of the worst of the four readings.
"""
from __future__ import annotations

import json
import math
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
SERIES, REP = 4, 50


def measure(fa_fn, fb_fn, restore):
    """Capture-order-balanced A,B,B,A and return the four combined readings."""
    a1 = capture(fa_fn)
    b1 = capture(fb_fn)
    b2 = capture(fb_fn)
    a2 = capture(fa_fn)
    series = []
    for i in range(SERIES):
        fa, fb = ((a1, b2) if i % 2 == 0 else (a2, b1))
        ta, tb, order = graph_ab.paired_cupti_spans(
            fa.replay, fb.replay, setup=restore, warmup=20, rep=REP)
        series.append(graph_ab.paired_report(ta, tb, order))
    c = combine(series)
    c["a_us"] = statistics.median([s["a_median_us"] for s in series])
    c["b_us"] = statistics.median([s["b_median_us"] for s in series])
    del a1, b1, b2, a2
    torch.cuda.empty_cache()
    return c


def main():
    cand = load_candidate("cand_fused")
    dev = torch.device("cuda:0")
    report = {"protocol": ("arm-swapped: verdict = sqrt(fwd/rev), which cancels a "
                           "multiplicative B-position bias; also null-corrected "
                           "fwd/null. Verdict = worse of the two, on the worst of "
                           "{pooled, order_balanced, ab_median, ba_median}. "
                           f"{SERIES} series x {REP} paired indices per direction."),
              "shapes": {}}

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
            fwd = measure(stock(ws), candf(ws), restore)     # stock / cand
            rev = measure(candf(ws), stock(ws), restore)     # cand / stock
            nul = measure(stock(ws), stock(ws), restore)     # stock / stock
            keys = ("pooled", "order_balanced", "ab_median", "ba_median")
            swap = {k: math.sqrt(fwd["series_median"][k] / rev["series_median"][k])
                    for k in keys}
            corr = {k: fwd["series_median"][k] / nul["series_median"][k] for k in keys}
            verdict = min(min(swap.values()), min(corr.values()))
            shape[dname] = dict(
                fwd=fwd, rev=rev, null=nul,
                arm_swapped={k: round(v, 4) for k, v in swap.items()},
                null_corrected={k: round(v, 4) for k, v in corr.items()},
                verdict=round(verdict, 4))
            print(f"M={M:3d} {dname:12s} raw={fwd['worst_reading']:.4f}x  "
                  f"null={nul['worst_reading']:.4f}x  "
                  f"arm-swapped={min(swap.values()):.4f}x  "
                  f"null-corrected={min(corr.values()):.4f}x  "
                  f"-> VERDICT {verdict:.4f}x")
        report["shapes"][M] = shape

    binding = min(report["shapes"][M][d]["verdict"]
                  for M in (16, 32) for d in ("harness_ref",))
    bind_prod = min(report["shapes"][M]["production"]["verdict"] for M in (16, 32))
    report["binding_vs_harness_ref"] = round(binding, 4)
    report["binding_vs_production"] = round(bind_prod, 4)
    print(f"\nBINDING (worst shape) vs harness reference: {binding:.4f}x")
    print(f"BINDING (worst shape) vs production        : {bind_prod:.4f}x")
    print(f"gate = 1.15x -> harness {'PASS' if binding>=1.15 else 'FAIL'}, "
          f"production {'PASS' if bind_prod>=1.15 else 'FAIL'}")

    dst = Path("/home/qinhaiyan/glm52-fusion-goal-runs/tasks/norm_quant_qkv_decode/"
               "evidence/10_final_ab_bias_cancelled.json")
    dst.write_text(json.dumps(report, indent=2))
    print(f"wrote {dst}")


if __name__ == "__main__":
    main()
