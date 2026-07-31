"""Step 0 audit: what is actually in the region, and what is the ceiling?

Runs on GPU 0 only.  Answers, by measurement rather than assumption:

  A. Which kernels does the stock region launch, and how long is each?
  B. What does the region cost under CUDA-graph replay (the production mode)?
  C. **The ceiling control.**  Delete the norm+quant work from the graph entirely
     and re-time.  No fused kernel can beat "not running at all", so
     stock_region / gemm_only is a hard upper bound on any 3->1 fusion, and
     stock_region / (norm+gemm) bounds any 3->2 fusion.  (memory: "Measure the
     region ceiling before building".)

Everything shape-related comes from glm52_ops; nothing is restated here.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "testbench"))

from harness import glm52_ops as ops  # noqa: E402
import graph_ab  # noqa: E402

import deep_gemm  # noqa: E402
from sgl_kernel import fused_add_rmsnorm  # noqa: E402
from sglang.srt.layers.quantization.fp8_kernel import (  # noqa: E402
    sglang_per_token_group_quant_fp8,
)

OP, PHASE = "norm_quant_qkv", "decode"
REP = int(os.environ.get("REP", "60"))
WARMUP = int(os.environ.get("WARMUP", "20"))


def restorer(inp):
    h, r = inp["hidden"], inp["residual"]
    h0, r0 = inp["_hidden0"], inp["_residual0"]

    def _restore():
        h.copy_(h0)
        r.copy_(r0)
    return _restore


def stock_region(inp):
    """Byte-for-byte the reference sequence (glm52_ops._reference_fusion)."""
    hidden, residual = inp["hidden"], inp["residual"]
    fused_add_rmsnorm(hidden, residual, inp["norm_weight"], inp["eps"])
    x_fp8, x_scale = sglang_per_token_group_quant_fp8(
        hidden, inp["group_size"], column_major_scales=True,
        scale_tma_aligned=True, scale_ue8m0=True)
    deep_gemm.fp8_gemm_nt((x_fp8, x_scale), (inp["w_fp8"], inp["w_scale"]), inp["out"])


def capture(fn, inp, pool=None):
    """Warm, then capture a graph around fn.  Capture happens on a side stream."""
    restore = restorer(inp)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            restore()
            fn(inp)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    kw = dict(pool=pool) if pool is not None else {}
    with torch.cuda.graph(g, **kw):
        fn(inp)
    torch.cuda.synchronize()
    return g


def main():
    dev = torch.device("cuda:0")
    out_rows = {}
    for M in (16, 32):
        inp = ops.build_inputs(OP, PHASE, M, device=dev)
        restore = restorer(inp)

        # ── A. kernel enumeration (eager) ────────────────────────────────
        rows, span = graph_ab.enumerate_kernels(lambda: stock_region(inp), setup=restore)
        print(f"\n===== M={M} : stock region, eager, one iteration =====")
        for r in rows:
            print(f"  {r['start_us']:8.2f} -> {r['end_us']:8.2f}  "
                  f"({r['dur_us']:6.2f} us)  {r['name'][:78]}")
        dev_sum = sum(r["dur_us"] for r in rows)
        print(f"  span={span:.2f} us  sum(kernel dur)={dev_sum:.2f} us  "
              f"gap={span - dev_sum:.2f} us  ({100*(span-dev_sum)/span:.1f}% of span)")

        # Freeze the quantized activation produced by the stock path so the
        # control arms below can run the GEMM without re-quantizing.
        restore()
        fused_add_rmsnorm(inp["hidden"], inp["residual"], inp["norm_weight"], inp["eps"])
        xq, xs = sglang_per_token_group_quant_fp8(
            inp["hidden"], inp["group_size"], column_major_scales=True,
            scale_tma_aligned=True, scale_ue8m0=True)
        xq, xs = xq.clone(), xs.clone()
        restore()

        def gemm_only(_inp, xq=xq, xs=xs):
            deep_gemm.fp8_gemm_nt((xq, xs), (_inp["w_fp8"], _inp["w_scale"]), _inp["out"])

        def norm_gemm(_inp, xq=xq, xs=xs):
            fused_add_rmsnorm(_inp["hidden"], _inp["residual"],
                              _inp["norm_weight"], _inp["eps"])
            deep_gemm.fp8_gemm_nt((xq, xs), (_inp["w_fp8"], _inp["w_scale"]), _inp["out"])

        def normquant_only(_inp):
            fused_add_rmsnorm(_inp["hidden"], _inp["residual"],
                              _inp["norm_weight"], _inp["eps"])
            sglang_per_token_group_quant_fp8(
                _inp["hidden"], _inp["group_size"], column_major_scales=True,
                scale_tma_aligned=True, scale_ue8m0=True)

        arms = {
            "stock_3node": stock_region,
            "norm_gemm_2node": norm_gemm,
            "gemm_only_1node": gemm_only,
            "normquant_only": normquant_only,
        }
        graphs, res = {}, {}
        for name, fn in arms.items():
            graphs[name] = capture(fn, inp)
        # kernel node inventory per graph, from a replay
        print(f"\n----- M={M} : graph replay, per-arm -----")
        base = None
        for name in arms:
            g = graphs[name]
            rws, sp = graph_ab.enumerate_kernels(g.replay, setup=restore)
            names = [r["name"][:44] for r in rws]
            dsum = sum(r["dur_us"] for r in rws)
            # paired against stock for a real ratio
            ta, tb, order = graph_ab.paired_cupti_spans(
                graphs["stock_3node"].replay, g.replay, setup=restore,
                warmup=WARMUP, rep=REP)
            rep_ = graph_ab.paired_report(ta, tb, order)
            res[name] = dict(nodes=len(rws), kernel_names=names,
                             kernel_dur_sum_us=round(dsum, 3),
                             replay_span_us=round(sp, 3), paired_vs_stock=rep_)
            print(f"  {name:18s} nodes={len(rws)} span={sp:7.2f}us "
                  f"kern_sum={dsum:6.2f}us  gap={sp-dsum:6.2f}us  "
                  f"median={rep_['b_median_us']:7.3f}us  "
                  f"stock/arm={rep_['readings']['pooled']:.4f}x "
                  f"(worst {rep_['worst']:.4f}x)")
            for n in names:
                print(f"      · {n}")
        out_rows[M] = dict(eager_kernels=rows, eager_span_us=round(span, 3),
                           eager_kernel_sum_us=round(dev_sum, 3), graph=res)
        del graphs
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    dst = Path("/home/qinhaiyan/glm52-fusion-goal-runs/tasks/norm_quant_qkv_decode/"
               "evidence/00_region_audit.json")
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(dict(
        gpu=torch.cuda.get_device_name(0),
        l2_bytes=torch.cuda.get_device_properties(0).L2_cache_size,
        rep=REP, warmup=WARMUP, data=out_rows), indent=2))
    print(f"\nwrote {dst}")


if __name__ == "__main__":
    main()
