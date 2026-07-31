"""The airtight floor: this kernel's own cost, stripped in stages.

05_physical_floor.py used a Triton stand-in, which is not strictly comparable —
different access pattern (masked 8192-wide) and different launch geometry.  Here
the floor arms are the SAME kernel, same grid, same block, same uint4 vector
width, with work removed:

  MEM  : read hidden+residual, write residual.  Mandatory traffic; no correct
         fused candidate can do less.
  RED  : + the RMS row reduction (two __syncthreads, 24-warp butterfly).
  NORM : + the norm-weight read and the normed bf16 value.
  FULL : + quantization, the amax sub-warp reductions and the packed scale.

MEM + the frozen GEMM is therefore the hard, physically attainable ceiling for
the entire 3 -> 2 fusion identity, measured on the same code path that the
candidate uses.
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
MODES = {"MEM": 1, "RED": 2, "NORM": 3, "FULL": 0}


def main():
    cand = load_candidate("cand_fused")
    dev = torch.device("cuda:0")
    report = {"modes": MODES, "shapes": {}}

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

        def leaf(mode):
            return lambda: cand.fused_norm_quant_mode(
                h, r, inp["norm_weight"], inp["eps"], inp["group_size"], mode)

        # ── leaf ablation ──
        gm = {k: capture(leaf(v)) for k, v in MODES.items()}
        base = capture(leaf(MODES["MEM"]))
        leaf_us = {}
        for k in MODES:
            ta, tb, o = graph_ab.paired_cupti_spans(
                base.replay, gm[k].replay, setup=restore, warmup=20, rep=60)
            rp = graph_ab.paired_report(ta, tb, o)
            leaf_us[k] = rp["b_median_us"]
        prev = None
        for k in ("MEM", "RED", "NORM", "FULL"):
            d = "" if prev is None else f"  (+{leaf_us[k]-prev:.3f} us)"
            print(f"M={M:3d} LEAF {k:5s} {leaf_us[k]:7.3f} us{d}")
            prev = leaf_us[k]
        del gm, base
        torch.cuda.empty_cache()

        # ── region ceiling from the MEM arm ──
        def mk(ws, mode):
            def fn():
                if mode == "stock":
                    fused_add_rmsnorm(h, r, inp["norm_weight"], inp["eps"])
                    q, s = sglang_per_token_group_quant_fp8(
                        h, inp["group_size"], column_major_scales=True,
                        scale_tma_aligned=True, scale_ue8m0=True)
                    deep_gemm.fp8_gemm_nt((q, s), (inp["w_fp8"], ws), inp["out"])
                    return
                cand.fused_norm_quant_mode(h, r, inp["norm_weight"], inp["eps"],
                                           inp["group_size"], MODES["MEM"])
                deep_gemm.fp8_gemm_nt((xq, xs), (inp["w_fp8"], ws), inp["out"])
            return fn

        shape = {"leaf_us": leaf_us}
        for dname, ws in (("harness_ref", inp["w_scale"]), ("production", wsp)):
            a1 = capture(mk(ws, "stock"))
            b1 = capture(mk(ws, "mem"))
            b2 = capture(mk(ws, "mem"))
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
            shape[dname] = dict(stock_us=ref_us, mem_region_us=arm_us, combined=c)
            print(f"M={M:3d} REGION {dname:12s} stock={ref_us:7.3f} "
                  f"MEM-ceiling={arm_us:7.3f}  CEILING={c['worst_reading']:.4f}x "
                  f"{c['series_median']}")
            del a1, b1, b2, a2
            torch.cuda.empty_cache()
        report["shapes"][M] = shape

    dst = Path("/home/qinhaiyan/glm52-fusion-goal-runs/tasks/norm_quant_qkv_decode/"
               "evidence/06_own_kernel_floor.json")
    dst.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {dst}")


if __name__ == "__main__":
    main()
