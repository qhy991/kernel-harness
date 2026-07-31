"""Leaf timer: the fused norm+quant kernel vs the two stock kernels it replaces.

Same cold-L2 CUDA-graph discipline as graph_region_bench, but on the leaf only, so
kernel-shape iteration does not have to pay for the GEMM and deep_gemm's weight-scale
repack.  Reports achieved HBM bandwidth against the region's own traffic model, which
is what says how much of the gap to the floor is left.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

_REPO = Path(__file__).resolve().parents[2]
_HARNESS = _REPO / "testbench" / "harness"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ops = _load("_tb_glm52_ops", _HARNESS / "glm52_ops.py")
bench = _load("_grb", Path(__file__).resolve().parent / "graph_region_bench.py")

K = 6144


def traffic(M: int, fused: bool) -> float:
    """Bytes the arm must move.  Fused: read hidden+residual, write residual+x_fp8+scale.
    Stock additionally writes and re-reads the normalized bf16 activation."""
    b = M * K * 2 * 2 + M * K * 2 + M * K + M * (K // 128)
    if not fused:
        b += 2 * M * K * 2
    return float(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default=str(Path(__file__).resolve().parent /
                                             "variants" / "gate_v1_fusednq"))
    ap.add_argument("--M", type=int, nargs="*", default=[1024, 2048, 4096])
    ap.add_argument("--reps", type=int, default=60)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--tag", default="leaf")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    dev = torch.device(args.device)
    torch.cuda.set_device(dev)

    cand = _load("_cand_leaf", Path(args.variant) / "candidate.py")
    from sgl_kernel import fused_add_rmsnorm
    from sglang.srt.layers.quantization.fp8_kernel import (
        sglang_per_token_group_quant_fp8)

    rows = []
    for M in args.M:
        ins = ops.build_inputs("norm_quant_gate", "prefill", M, 65536, dev, 0)
        h0, r0 = ins["_hidden0"], ins["_residual0"]

        def reset():
            ins["hidden"].copy_(h0)
            ins["residual"].copy_(r0)
            torch.cuda.synchronize()

        def stock():
            fused_add_rmsnorm(ins["hidden"], ins["residual"], ins["norm_weight"],
                              ins["eps"])
            sglang_per_token_group_quant_fp8(
                ins["hidden"], 128, column_major_scales=True,
                scale_tma_aligned=True, scale_ue8m0=True)

        xq, xs = cand._alloc_quant_outputs(M, K, dev)

        def fused():
            cand._ext.fused_add_rmsnorm_quant_ue8m0(
                ins["hidden"], ins["residual"], ins["norm_weight"], xq, xs,
                ins["eps"], cand.ROWS_PER_BLOCK, cand.SMEM_STAGE)

        pool = torch.cuda.graph_pool_handle()
        reset()
        gS = bench.capture(stock, pool)
        reset()
        gF = bench.capture(fused, pool)
        reset()
        flush = bench.Flusher(dev)
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
        for _ in range(5):
            bench._one(gS, flush, ev[0], ev[1])
            bench._one(gF, flush, ev[2], ev[3])
        reset()
        # Device-kernel time from the profiler, not event-to-event: a single-node
        # graph replay carries ~5us of launch/event overhead, which would swamp the
        # very difference being measured.
        def kernel_us(g):
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                for _ in range(args.reps):
                    flush()
                    g.replay()
                torch.cuda.synchronize()
            tot = 0.0
            for e in prof.key_averages():
                k = e.key
                if e.self_device_time_total <= 0:
                    continue
                if "FillFunctor<signed char>" in k:      # the L2 flusher
                    continue
                tot += e.self_device_time_total
            return tot / args.reps
        sm = kernel_us(gS)
        reset()
        fm = kernel_us(gF)
        reset()
        rows.append({
            "M": M, "rows_per_block": cand.ROWS_PER_BLOCK,
            "stock_pair_us": round(sm, 3), "fused_us": round(fm, 3),
            "leaf_speedup": round(sm / fm, 4),
            "stock_TBps": round(traffic(M, False) / (sm * 1e-6) / 1e12, 3),
            "fused_TBps": round(traffic(M, True) / (fm * 1e-6) / 1e12, 3),
            "fused_bytes_MB": round(traffic(M, True) / 1e6, 1),
        })
        print(f"M={M:5d} rows/blk={cand.ROWS_PER_BLOCK}  stock_pair={sm:7.2f}us "
              f"({rows[-1]['stock_TBps']:.2f} TB/s)   fused={fm:7.2f}us "
              f"({rows[-1]['fused_TBps']:.2f} TB/s)   leaf {sm/fm:.3f}x")
    if args.out:
        Path(args.out).write_text(json.dumps({"tag": args.tag, "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
