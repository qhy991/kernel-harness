#!/usr/bin/env python
"""Run the CUDA-graph containing-region gate for norm_quant_gate decode.

Lanes, in the order that matters:

  null      stock vs stock            — the protocol's own noise floor. Any
                                        candidate margin smaller than this
                                        lane's spread is an artifact.
  ceiling   stock vs gemm-only        — delete norm+quant from the graph
                                        entirely. NO fusion can beat this; if
                                        the ceiling misses the gate the search
                                        is over (MEMORY: measure the region
                                        ceiling before building).
  v1        stock vs nqg_v1           — the real fused candidate.
  prod      stock vs prepacked-wscale — how much of the reference region is the
                                        per-call fp32->ue8m0 WEIGHT-scale repack
                                        that production hoists to load time.
                                        Diagnostic only, never a promotion claim.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
TASK = HERE.parent
sys.path.insert(0, str(TASK.parents[2] / "harness"))
sys.path.insert(0, str(HERE))
import glm52_ops as ops            # noqa: E402
import graph_region_ab as ab       # noqa: E402


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_arms(inputs, variant_mod):
    import deep_gemm
    from sgl_kernel import fused_add_rmsnorm
    from sglang.srt.layers.quantization.fp8_kernel import (
        sglang_per_token_group_quant_fp8)

    hidden, residual = inputs["hidden"], inputs["residual"]
    nw, eps, gs = inputs["norm_weight"], inputs["eps"], inputs["group_size"]
    wq, ws, out = inputs["w_fp8"], inputs["w_scale"], inputs["out"]

    def stock():
        fused_add_rmsnorm(hidden, residual, nw, eps)
        xq, xs = sglang_per_token_group_quant_fp8(
            hidden, gs, column_major_scales=True, scale_tma_aligned=True,
            scale_ue8m0=True)
        deep_gemm.fp8_gemm_nt((xq, xs), (wq, ws), out)
        return out, residual

    def v1():
        return variant_mod.run(inputs)

    # persistent legal activation for the gemm-only ceiling
    xq0, xs0 = sglang_per_token_group_quant_fp8(
        hidden, gs, column_major_scales=True, scale_tma_aligned=True,
        scale_ue8m0=True)
    xq0, xs0 = xq0.clone(), xs0.clone()

    def gemm_only():
        deep_gemm.fp8_gemm_nt((xq0, xs0), (wq, ws), out)
        return out, residual

    # production-shaped weight scale: packed ONCE at "load time", exactly what
    # deepgemm_w8a8_block_fp8_linear_with_fallback passes. Diagnostic only.
    ws_packed = deep_gemm.transform_sf_into_required_layout(
        ws, mn=inputs["N"], k=inputs["K"], recipe=(1, 128, 128),
        is_sfa=False).clone()

    def prod_shaped():
        fused_add_rmsnorm(hidden, residual, nw, eps)
        xq, xs = sglang_per_token_group_quant_fp8(
            hidden, gs, column_major_scales=True, scale_tma_aligned=True,
            scale_ue8m0=True)
        deep_gemm.fp8_gemm_nt((xq, xs), (wq, ws_packed), out)
        return out, residual

    def v1_prod():
        xq, xs = variant_mod.nqg_fused_norm_quant(hidden, residual, nw, eps)
        deep_gemm.fp8_gemm_nt((xq, xs), (wq, ws_packed), out)
        return out, residual

    # ── PDL attribution: deep_gemm's PDL is OFF by default in this env ──
    def stock_pdl():
        saved = deep_gemm.get_pdl()
        try:
            deep_gemm.set_pdl(True)
            fused_add_rmsnorm(hidden, residual, nw, eps)
            xq, xs = sglang_per_token_group_quant_fp8(
                hidden, gs, column_major_scales=True, scale_tma_aligned=True,
                scale_ue8m0=True)
            deep_gemm.fp8_gemm_nt((xq, xs), (wq, ws), out)
        finally:
            deep_gemm.set_pdl(saved)
        return out, residual

    # ── floor probes: the cheapest possible occupant of the fused-node slot ──
    import floor_kernels as fk
    f_empty, f_traffic, f_split, _fkeep = fk.make_floor_probes(
        hidden, residual, nw, inputs["K"])

    def floor_empty():
        f_empty()
        deep_gemm.fp8_gemm_nt((xq0, xs0), (wq, ws), out)
        return out, residual

    def floor_traffic():
        f_traffic()
        deep_gemm.fp8_gemm_nt((xq0, xs0), (wq, ws), out)
        return out, residual

    def floor_traffic_split():
        f_split()
        deep_gemm.fp8_gemm_nt((xq0, xs0), (wq, ws), out)
        return out, residual

    arms = dict(stock=stock, v1=v1, gemm_only=gemm_only,
                floor_traffic_split=floor_traffic_split,
                prod_shaped=prod_shaped, v1_prod=v1_prod, stock_pdl=stock_pdl,
                floor_empty=floor_empty, floor_traffic=floor_traffic)
    return arms, (xq0, xs0, ws_packed, _fkeep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--M", type=int, nargs="+", default=[16, 32])
    ap.add_argument("--series", type=int, default=3)
    ap.add_argument("--pairs", type=int, default=30)
    ap.add_argument("--warmup-pairs", type=int, default=5)
    ap.add_argument("--variant", default=str(TASK / "variants" /
                                             "nqg_v1_fused_norm_quant.py"))
    ap.add_argument("--variant2", default=str(TASK / "variants" /
                                             "nqg_v2_pdl.py"))
    ap.add_argument("--lanes", nargs="+",
                    default=["null", "ceiling", "floor_empty", "floor_traffic",
                             "v1", "v2", "stock_pdl", "prod"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--raw", action="store_true", help="persist every sample")
    ap.add_argument("--timer", default="cupti", choices=["cupti", "event"])
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    mod = load(args.variant, "nqg_variant")
    mod2 = load(args.variant2, "nqg_variant2")
    props = torch.cuda.get_device_properties(dev)

    report = {"gpu": props.name, "sms": props.multi_processor_count,
              "uuid": str(getattr(props, "uuid", None)),
              "variant": args.variant, "lanes": {}, "torch": torch.__version__}

    for M in args.M:
        inputs = ops.build_inputs("norm_quant_gate", "decode", M, ops.DEFAULT_S,
                                  dev, ops.DEFAULT_SEED)
        h0, r0 = inputs["_hidden0"].clone(), inputs["_residual0"].clone()

        def restore():
            inputs["hidden"].copy_(h0)
            inputs["residual"].copy_(r0)

        arms, _keep = build_arms(inputs, mod)
        arms["v2"] = lambda: mod2.run(inputs)
        pairs = {
            "null":       ("stock", "stock"),
            "ceiling":    ("stock", "gemm_only"),
            "v1":         ("stock", "v1"),
            "prod":       ("stock", "prod_shaped"),
            "v1_vs_prod": ("prod_shaped", "v1_prod"),
            "v2":         ("stock", "v2"),
            "stock_pdl":  ("stock", "stock_pdl"),
            "floor_empty": ("stock", "floor_empty"),
            "floor_traffic": ("stock", "floor_traffic"),
            "floor_traffic_split": ("stock", "floor_traffic_split"),
        }
        for lane in args.lanes:
            a, b = pairs[lane]
            tag = f"M{M}/{lane}"
            res = ab.run_ab(arms[a], arms[b], restore, series=args.series,
                            pairs=args.pairs, warmup_pairs=args.warmup_pairs,
                            device=dev, tag=tag, timer=args.timer)
            res["arms"] = {"A": a, "B": b}
            print(ab.summarize(res), flush=True)
            if not args.raw:
                res.pop("raw", None)
            report["lanes"][tag] = res
        del inputs, arms
        torch.cuda.empty_cache()

    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2))
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
