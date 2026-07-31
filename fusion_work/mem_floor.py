"""The physical floor: what does the region cost with a kernel that does only
the traffic every fused candidate is *required* to do?

The `nop` FLOOR arm in 03_ceiling_control.py is not physically attainable — it
reads nothing.  Any fused norm+quant kernel must, at minimum:
    read  hidden[M,K] bf16 and residual[M,K] bf16
    write residual[M,K] bf16          (it is a gated output)
That is the mandatory traffic.  MEMFLOOR is exactly that and nothing else: no
row reduction, no barrier, no norm weight, no quantization, no fp8 store.  It is
numerically wrong on purpose; only its timing is meaningful.

MEMFLOOR + the frozen GEMM is therefore the hard, physically attainable ceiling
for the whole 3 -> 2 fusion identity.  If it does not clear the gate, no amount
of kernel engineering on this identity will.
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
def _mem_floor(h_ptr, r_ptr, K: tl.constexpr, BLOCK: tl.constexpr):
    m = tl.program_id(0)
    o = tl.arange(0, BLOCK)
    mask = o < K
    hh = tl.load(h_ptr + m * K + o, mask=mask, other=0.0)
    rr = tl.load(r_ptr + m * K + o, mask=mask, other=0.0)
    tl.store(r_ptr + m * K + o, hh + rr, mask=mask)


def main():
    cand = load_candidate("cand_fused")
    dev = torch.device("cuda:0")
    report = {"note": "MEMFLOOR = mandatory traffic only (read hidden+residual, "
                      "write residual); numerically wrong by construction",
              "shapes": {}}

    for M in (16, 32):
        inp = ops.build_inputs(OP, PHASE, M, device=dev)
        h, r = inp["hidden"], inp["residual"]
        h0, r0 = inp["_hidden0"], inp["_residual0"]
        K = inp["K"]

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

        def memfloor_leaf():
            _mem_floor[(M,)](h, r, K, 8192, num_warps=32)

        def mk(ws, mode):
            def fn():
                if mode == "stock":
                    fused_add_rmsnorm(h, r, inp["norm_weight"], inp["eps"])
                    q, s = sglang_per_token_group_quant_fp8(
                        h, inp["group_size"], column_major_scales=True,
                        scale_tma_aligned=True, scale_ue8m0=True)
                    deep_gemm.fp8_gemm_nt((q, s), (inp["w_fp8"], ws), inp["out"])
                    return
                memfloor_leaf()
                deep_gemm.fp8_gemm_nt((xq, xs), (inp["w_fp8"], ws), inp["out"])
            return fn

        # leaf comparison first
        gl = {"memfloor": capture(memfloor_leaf),
              "fused": capture(lambda: cand.fused_norm_quant(
                  h, r, inp["norm_weight"], inp["eps"], inp["group_size"]))}
        ta, tb, o = graph_ab.paired_cupti_spans(gl["memfloor"].replay,
                                                gl["fused"].replay,
                                                setup=restore, warmup=20, rep=60)
        lp = graph_ab.paired_report(ta, tb, o)
        print(f"M={M:3d} LEAF   memfloor={lp['a_median_us']:.3f} us   "
              f"fused={lp['b_median_us']:.3f} us   "
              f"fused is {lp['b_median_us']-lp['a_median_us']:.3f} us above the "
              f"mandatory-traffic floor")
        del gl
        torch.cuda.empty_cache()

        shape = {"leaf": dict(memfloor_us=lp["a_median_us"], fused_us=lp["b_median_us"])}
        for dname, ws in (("harness_ref", inp["w_scale"]), ("production", wsp)):
            a1 = capture(mk(ws, "stock"))
            b1 = capture(mk(ws, "memfloor"))
            b2 = capture(mk(ws, "memfloor"))
            a2 = capture(mk(ws, "stock"))
            series = []
            for i in range(SERIES):
                fa, fb = ((a1, b2) if i % 2 == 0 else (a2, b1))
                ta, tb, order = graph_ab.paired_cupti_spans(
                    fa.replay, fb.replay, setup=restore, warmup=20, rep=REP)
                series.append(graph_ab.paired_report(ta, tb, order))
            c = combine(series)
            ref_us = statistics.median([s["a_median_us"] for s in series])
            arm_us = statistics.median([s["b_median_us"] for s in series])
            shape[dname] = dict(ref_us=ref_us, memfloor_region_us=arm_us, combined=c)
            print(f"M={M:3d} REGION {dname:12s} stock={ref_us:7.3f} "
                  f"MEMFLOOR={arm_us:7.3f}  CEILING={c['worst_reading']:.4f}x  "
                  f"{c['series_median']}")
            del a1, b1, b2, a2
            torch.cuda.empty_cache()
        report["shapes"][M] = shape

    dst = Path("/home/qinhaiyan/glm52-fusion-goal-runs/tasks/norm_quant_qkv_decode/"
               "evidence/05_physical_floor.json")
    dst.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {dst}")


if __name__ == "__main__":
    main()
