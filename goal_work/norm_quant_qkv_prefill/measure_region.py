"""Gate-3 measurement: paired-interleaved CUDA-graph containing-region A/B.

Placement protocol. The 4.2% null between two captures of the *identical* stock
callable (diag_capture_bias.py) is a graph-private memory-pool placement term:
``sglang_per_token_group_quant_fp8`` allocates x_fp8 / x_scale INSIDE the
captured region, so each capture gets different addresses, while arms that
allocate nothing inside (gemm_only, norm_only) null at 1.001 across four
captures. Both arms here therefore write into ONE pre-allocated workspace set
and call the same underlying op the wrapper calls
(``per_token_group_quant_8bit_v2``), so the arms differ only in the kernel under
test. ``stock_alloc`` is kept as a control to prove the substitution did not
change what is being measured.

Arms (all captured, all sharing one workspace set):

  stock_alloc  the literal reference: allocates inside the region
  stock_ext    same three kernels, x_fp8/x_scale pre-allocated  <- gate denominator
  cand         fused norm+quant  ->  deep_gemm.fp8_gemm_nt      <- gate numerator
  cand_null    second capture of cand                           <- noise floor
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

import graph_ab as gab                                            # noqa: E402
from fused_nq import fused_add_rmsnorm_quant, make_scale_buffers  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ops = _load("_glm52_ops", REPO / "testbench/harness/glm52_ops.py")

from sgl_kernel import fused_add_rmsnorm                          # noqa: E402
from sglang.srt.layers.quantization import fp8_kernel as fk       # noqa: E402
from sglang.srt.layers.quantization.fp8_kernel import (           # noqa: E402
    sglang_per_token_group_quant_fp8)
from sglang.jit_kernel.per_token_group_quant_8bit_v2 import (     # noqa: E402
    per_token_group_quant_8bit_v2)
import deep_gemm                                                  # noqa: E402


def build(M, device, num_warps):
    inputs = ops.build_inputs("norm_quant_qkv", "prefill", M, ops.DEFAULT_S, device, 0)
    K, N = inputs["K"], inputs["N"]
    hidden, residual, w = inputs["hidden"], inputs["residual"], inputs["norm_weight"]
    eps, gsz, out = inputs["eps"], inputs["group_size"], inputs["out"]
    w_fp8, w_scale = inputs["w_fp8"], inputs["w_scale"]

    # ── the one shared workspace set, allocated before any capture ──
    x_fp8 = torch.empty((M, K), device=device, dtype=torch.float8_e4m3fn)
    s_base, s_view = make_scale_buffers(M, K, device)
    torch.cuda.synchronize()

    def _stock_quant_ext():
        per_token_group_quant_8bit_v2(
            hidden, x_fp8, s_view, gsz, 1e-10, fk.fp8_min, fk.fp8_max,
            scale_ue8m0=True, fuse_silu_and_mul=False, masked_m=None)

    def stock_alloc():
        fused_add_rmsnorm(hidden, residual, w, eps)
        q, s = sglang_per_token_group_quant_fp8(
            hidden, gsz, column_major_scales=True, scale_tma_aligned=True,
            scale_ue8m0=True)
        deep_gemm.fp8_gemm_nt((q, s), (w_fp8, w_scale), out)

    def stock_ext():
        fused_add_rmsnorm(hidden, residual, w, eps)
        _stock_quant_ext()
        deep_gemm.fp8_gemm_nt((x_fp8, s_view), (w_fp8, w_scale), out)

    def cand():
        fused_add_rmsnorm_quant(hidden, residual, w, eps, x_fp8, s_base, s_view,
                                num_warps=num_warps)
        deep_gemm.fp8_gemm_nt((x_fp8, s_view), (w_fp8, w_scale), out)

    def nq_stock():
        fused_add_rmsnorm(hidden, residual, w, eps)
        _stock_quant_ext()

    def nq_cand():
        fused_add_rmsnorm_quant(hidden, residual, w, eps, x_fp8, s_base, s_view,
                                num_warps=num_warps)

    return inputs, dict(stock_alloc=stock_alloc, stock_ext=stock_ext, cand=cand,
                        cand_null=cand, stock_ext_null=stock_ext,
                        nq_stock=nq_stock, nq_cand=nq_cand)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--M", type=int, nargs="+", default=[1024, 2048, 4096])
    ap.add_argument("--num-warps", type=int, default=8)
    ap.add_argument("--series", type=int, default=4)
    ap.add_argument("--pairs", type=int, default=10)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--timer", choices=("cupti", "event"), default="cupti")
    args = ap.parse_args()

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    report = {"timer": args.timer, "gpu": props.name, "uuid": str(torch.cuda.get_device_properties(0).uuid)
              if hasattr(props, "uuid") else None,
              "num_warps": args.num_warps, "shapes": {},
              "protocol": "cuda-graph replay, cold L2, paired interleaved AB/BA, "
                          "shared pre-allocated workspace, worst of "
                          "{pooled, paired-median, AB, BA, order-balanced, worst-series}"}
    flush = gab.L2Flusher(device)

    for M in args.M:
        inputs, arms = build(M, device, args.num_warps)
        graphs = {}
        for name in ("stock_ext", "cand", "stock_alloc", "nq_stock", "nq_cand",
                     "cand_null", "stock_ext_null"):
            graphs[name] = gab.capture(arms[name])
        torch.cuda.synchronize()

        shape = {"M": M}
        pairs = [("stock_ext", "cand", "REGION GATE"),
                 ("stock_ext", "stock_ext_null", "null(stock)"),
                 ("cand", "cand_null", "null(cand)"),
                 ("stock_ext", "stock_alloc", "protocol control"),
                 ("nq_stock", "nq_cand", "leaf norm+quant")]
        for a, b, label in pairs:
            fn = (gab.paired_ab_cupti if args.timer == 'cupti' else gab.paired_ab)
            r = fn(graphs[a], graphs[b], a, b, flush=flush,
                   series=args.series, pairs=args.pairs)
            s = r.summary()
            s["label"] = label
            shape[f"{a}_vs_{b}"] = s
            print(f"M={M:5d} {label:17s} {a:14s}{s['a_us_median']:8.2f}us  "
                  f"{b:14s}{s['b_us_median']:8.2f}us   worst={s['speedup_worst']:.4f}  "
                  f"pooled={s['speedup_pooled']:.4f}  "
                  f"series={s['speedup_per_series']}")
        report["shapes"][str(M)] = shape
        print()
        del graphs
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
