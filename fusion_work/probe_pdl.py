"""Identity 2 probe: can the GEMM's prologue hide behind the fused kernel?

Both stock activation kernels already emit griddepcontrol, and deep_gemm's
sm100_fp8_fp4_gemm_1d1d places `cudaGridDependencySynchronize()` AFTER barrier
init and tensor-memory allocation but BEFORE the TMA load warp starts.  So PDL
cannot prefetch W, but it can overlap the GEMM's prologue (tmem allocation is
the expensive part) with the tail of the activation kernel.  Memory says PDL
overlap needs CTA residency: the producer here uses 16-32 CTAs of 148, so the
consumer's CTAs can be co-resident — the precondition holds.

deep_gemm.set_pdl is a PROCESS GLOBAL.  It is saved and restored in a finally
(plan.md §2.6); a leak would contaminate the reference arm and invalidate the
whole run.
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
SERIES, REP = 3, 40


def main():
    cand = load_candidate("cand_fused")
    dev = torch.device("cuda:0")
    saved_pdl = deep_gemm.get_pdl()
    print(f"deep_gemm.get_pdl() on entry = {saved_pdl}")
    report = {"pdl_on_entry": bool(saved_pdl), "shapes": {}}
    try:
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

            def fused(ws):
                def fn():
                    q, s = cand.fused_norm_quant(h, r, inp["norm_weight"],
                                                 inp["eps"], inp["group_size"])
                    deep_gemm.fp8_gemm_nt((q, s), (inp["w_fp8"], ws), inp["out"])
                return fn

            shape_res = {}
            for dname, ws in (("harness_ref", inp["w_scale"]), ("production", wsp)):
                # Both arms are captured under the SAME pdl setting, so the
                # setting is a property of the pair, never a hidden difference.
                per_pdl = {}
                for pdl in (False, True):
                    deep_gemm.set_pdl(pdl)
                    a1 = capture(stock(ws))
                    b1 = capture(fused(ws))
                    b2 = capture(fused(ws))
                    a2 = capture(stock(ws))
                    series = []
                    for i in range(SERIES):
                        fa, fb = ((a1, b2) if i % 2 == 0 else (a2, b1))
                        ta, tb, order = graph_ab.paired_cupti_spans(
                            fa.replay, fb.replay, setup=restore, warmup=15, rep=REP)
                        series.append(graph_ab.paired_report(ta, tb, order))
                    c = combine(series)
                    ref_us = statistics.median([s["a_median_us"] for s in series])
                    arm_us = statistics.median([s["b_median_us"] for s in series])
                    per_pdl[str(pdl)] = dict(ref_us=ref_us, cand_us=arm_us, combined=c)
                    print(f"M={M:3d} {dname:12s} pdl={str(pdl):5s} "
                          f"ref={ref_us:7.3f} cand={arm_us:7.3f} "
                          f"worst={c['worst_reading']:.4f}x")
                    del a1, b1, b2, a2
                    torch.cuda.empty_cache()
                shape_res[dname] = per_pdl
            report["shapes"][M] = shape_res
    finally:
        deep_gemm.set_pdl(saved_pdl)
        print(f"restored deep_gemm.set_pdl({saved_pdl}); "
              f"now = {deep_gemm.get_pdl()}")
        report["pdl_restored_to"] = bool(deep_gemm.get_pdl())

    dst = Path("/home/qinhaiyan/glm52-fusion-goal-runs/tasks/norm_quant_qkv_decode/"
               "evidence/04_pdl_probe.json")
    dst.write_text(json.dumps(report, indent=2))
    print(f"wrote {dst}")


if __name__ == "__main__":
    main()
