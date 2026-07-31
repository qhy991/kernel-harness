#!/usr/bin/env python
"""Reconnaissance for norm_quant_gate decode: what is actually in the region?

CPU-cheap, GPU-light. Answers, before any kernel is written:
  1. How many device kernels does the stock region launch, and what are they?
  2. What is each kernel's device time (eager, cold L2)?
  3. What does the region cost under CUDA-graph replay?
  4. What is the graph-replay floor (empty graph) on this box?
  5. Node-deletion ceilings (see MEMORY: measure the region ceiling before building):
       - quant+gemm  (rmsnorm node deleted)  -> ceiling for a norm+quant fusion (3->2)
       - gemm only   (norm+quant deleted)    -> ceiling for a full fusion  (3->1)

Nothing here promotes anything; it bounds what is worth building.
"""
from __future__ import annotations

import json
import os
import statistics
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
HARNESS = HERE.parents[3] / "harness"
sys.path.insert(0, str(HARNESS))
import glm52_ops as ops  # noqa: E402

OP, PHASE = "norm_quant_gate", "decode"


def _l2_buf(device):
    n = torch.cuda.get_device_properties(device).L2_cache_size * 2
    return torch.empty(n, dtype=torch.int8, device=device)


# ── the arms ────────────────────────────────────────────────────────────────
def make_arms(inputs):
    from sgl_kernel import fused_add_rmsnorm
    from sglang.srt.layers.quantization.fp8_kernel import (
        sglang_per_token_group_quant_fp8)
    import deep_gemm

    hidden, residual = inputs["hidden"], inputs["residual"]
    nw, eps, gs = inputs["norm_weight"], inputs["eps"], inputs["group_size"]
    wq, ws, out = inputs["w_fp8"], inputs["w_scale"], inputs["out"]

    def stock():
        fused_add_rmsnorm(hidden, residual, nw, eps)
        x_fp8, x_scale = sglang_per_token_group_quant_fp8(
            hidden, gs, column_major_scales=True, scale_tma_aligned=True,
            scale_ue8m0=True)
        deep_gemm.fp8_gemm_nt((x_fp8, x_scale), (wq, ws), out)
        return out, residual

    def norm_only():
        fused_add_rmsnorm(hidden, residual, nw, eps)

    def quant_only():
        return sglang_per_token_group_quant_fp8(
            hidden, gs, column_major_scales=True, scale_tma_aligned=True,
            scale_ue8m0=True)

    def ctrl_no_norm():  # 2 nodes: ceiling for collapsing norm into quant
        x_fp8, x_scale = sglang_per_token_group_quant_fp8(
            hidden, gs, column_major_scales=True, scale_tma_aligned=True,
            scale_ue8m0=True)
        deep_gemm.fp8_gemm_nt((x_fp8, x_scale), (wq, ws), out)
        return out, residual

    # gemm-only needs a persistent, legal fp8 activation + scale
    xq0, xs0 = sglang_per_token_group_quant_fp8(
        hidden, gs, column_major_scales=True, scale_tma_aligned=True,
        scale_ue8m0=True)
    xq0 = xq0.clone()
    xs0 = xs0.clone()

    def ctrl_gemm_only():  # 1 node: ceiling for a full 3->1 fusion
        deep_gemm.fp8_gemm_nt((xq0, xs0), (wq, ws), out)
        return out, residual

    def ctrl_empty():
        return None

    return dict(stock=stock, norm_only=norm_only, quant_only=quant_only,
                ctrl_no_norm=ctrl_no_norm, ctrl_gemm_only=ctrl_gemm_only,
                ctrl_empty=ctrl_empty), (xq0, xs0)


# ── per-kernel breakdown (eager) ────────────────────────────────────────────
def kernel_breakdown(fn, restore, n=20):
    from torch.profiler import ProfilerActivity, profile
    for _ in range(5):
        restore()
        fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA], record_shapes=False) as prof:
        for _ in range(n):
            restore()
            fn()
        torch.cuda.synchronize()
    rows = {}
    for e in prof.key_averages():
        if e.device_time_total > 0 and e.device_type.name != "CPU" or e.self_device_time_total > 0:
            if e.self_device_time_total > 0:
                rows[e.key] = dict(count=e.count,
                                   us_per_region=e.self_device_time_total / n)
    return rows


# ── graph replay timing ─────────────────────────────────────────────────────
def capture(fn, warm=5):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warm):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    return g


def time_replay(g, reps=200, warm=50, cold_l2=None):
    for _ in range(warm):
        g.replay()
    torch.cuda.synchronize()
    st = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    en = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    for i in range(reps):
        if cold_l2 is not None:
            cold_l2.zero_()
        st[i].record()
        g.replay()
        en[i].record()
    torch.cuda.synchronize()
    return sorted(st[i].elapsed_time(en[i]) * 1e3 for i in range(reps))  # us


def graph_nodes(g, tag, outdir):
    p = outdir / f"graph_{tag}.dot"
    try:
        g.debug_dump(str(p))
        txt = p.read_text()
        # crude node count from the DOT dump
        n = sum(1 for ln in txt.splitlines() if "label" in ln and "->" not in ln)
        return n, str(p)
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def main():
    outdir = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
    outdir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    props = torch.cuda.get_device_properties(dev)
    report = {"gpu": props.name, "sms": props.multi_processor_count,
              "l2_bytes": props.L2_cache_size,
              "visible": os.environ.get("CUDA_VISIBLE_DEVICES"),
              "torch": torch.__version__, "shapes": {}}

    l2 = _l2_buf(dev)
    for M in (16, 32):
        inputs = ops.build_inputs(OP, PHASE, M, ops.DEFAULT_S, dev, ops.DEFAULT_SEED)
        h0, r0 = inputs["_hidden0"], inputs["_residual0"]

        def restore():
            inputs["hidden"].copy_(h0)
            inputs["residual"].copy_(r0)

        arms, _keep = make_arms(inputs)
        rec = {}

        # 1. eager per-kernel breakdown of the stock region
        restore()
        rec["eager_kernels"] = kernel_breakdown(arms["stock"], restore)

        # 2. graph replay per arm
        rec["graph"] = {}
        for tag in ("stock", "ctrl_no_norm", "ctrl_gemm_only", "norm_only",
                    "quant_only", "ctrl_empty"):
            restore()
            g = capture(arms[tag])
            nodes, dot = graph_nodes(g, f"M{M}_{tag}", outdir)
            cold = time_replay(g, cold_l2=l2)
            hot = time_replay(g, cold_l2=None)
            rec["graph"][tag] = {
                "nodes": nodes,
                "cold_l2_us": {"p10": cold[len(cold) // 10], "med": statistics.median(cold),
                               "p90": cold[len(cold) * 9 // 10]},
                "hot_us": {"p10": hot[len(hot) // 10], "med": statistics.median(hot),
                           "p90": hot[len(hot) * 9 // 10]},
            }
            del g
            torch.cuda.synchronize()

        report["shapes"][f"M{M}"] = rec
        del inputs
        torch.cuda.empty_cache()

    txt = json.dumps(report, indent=2)
    (outdir / "recon_region.json").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
