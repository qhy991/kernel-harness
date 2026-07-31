"""In-graph head-to-head of the identity-1 variants, with per-sample input reset.

Standalone (cold-L2, isolated launch) said wmode=1/pack=1 was the fastest
variant; the first in-graph region run said it was SLOWER than wmode=0/pack=0.
One of those two measurements is wrong, and the difference between them is that
neither restored the in-place ``residual`` between iterations. This script
resets hidden+residual from the pristine copies before every sample (outside the
timed window, exactly as the harness's clone_inputs does) and compares the
variants against each other AND against stock, in the same interleave.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from functools import partial
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

import graph_ab as gab                                    # noqa: E402
from variants import run_variant                          # noqa: E402
from fused_nq import make_scale_buffers, split_groups     # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ops = _load("_glm52_ops", REPO / "testbench/harness/glm52_ops.py")

from sgl_kernel import fused_add_rmsnorm                       # noqa: E402
from sglang.srt.layers.quantization import fp8_kernel as fk    # noqa: E402
from sglang.jit_kernel.per_token_group_quant_8bit_v2 import (  # noqa: E402
    per_token_group_quant_8bit_v2)
import deep_gemm                                               # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--M", type=int, nargs="+", default=[1024, 4096])
ap.add_argument("--series", type=int, default=4)
ap.add_argument("--pairs", type=int, default=10)
ap.add_argument("--no-reset", action="store_true",
                help="reproduce the contaminated protocol, for comparison")
args = ap.parse_args()

device = torch.device("cuda:0")
flush = gab.L2Flusher(device)
report = {"reset": not args.no_reset, "shapes": {}}

VARIANTS = [(0, 0), (1, 0), (0, 1), (1, 1)]

for M in args.M:
    inputs = ops.build_inputs("norm_quant_qkv", "prefill", M, ops.DEFAULT_S, device, 0)
    K = inputs["K"]
    hid, res, w = inputs["hidden"], inputs["residual"], inputs["norm_weight"]
    h0, r0 = inputs["_hidden0"], inputs["_residual0"]
    eps, gsz, out = inputs["eps"], inputs["group_size"], inputs["out"]
    w_fp8, w_scale = inputs["w_fp8"], inputs["w_scale"]
    x_fp8 = torch.empty((M, K), device=device, dtype=torch.float8_e4m3fn)
    s_base, s_view = make_scale_buffers(M, K, device)
    ng0, ng1 = split_groups(K // 128)
    torch.cuda.synchronize()

    def reset():
        hid.copy_(h0)
        res.copy_(r0)

    def stock():
        fused_add_rmsnorm(hid, res, w, eps)
        per_token_group_quant_8bit_v2(hid, x_fp8, s_view, gsz, 1e-10,
                                      fk.fp8_min, fk.fp8_max, scale_ue8m0=True,
                                      fuse_silu_and_mul=False, masked_m=None)
        deep_gemm.fp8_gemm_nt((x_fp8, s_view), (w_fp8, w_scale), out)

    def cand(wmode, pack):
        run_variant(hid, res, w, eps, x_fp8, s_base, s_view, ng0, ng1,
                    wmode=wmode, pack=pack, num_warps=4)
        deep_gemm.fp8_gemm_nt((x_fp8, s_view), (w_fp8, w_scale), out)

    graphs = {"stock": gab.capture(stock)}
    for wm, pk in VARIANTS:
        graphs[f"w{wm}p{pk}"] = gab.capture(partial(cand, wm, pk))
    graphs["stock_null"] = gab.capture(stock)
    torch.cuda.synchronize()

    shape = {}
    rst = None if args.no_reset else reset
    for name in [f"w{wm}p{pk}" for wm, pk in VARIANTS] + ["stock_null"]:
        r = gab.paired_ab_cupti(graphs["stock"], graphs[name], "stock", name,
                                flush=flush, series=args.series,
                                pairs=args.pairs, reset=rst)
        s = r.summary()
        shape[name] = s
        print(f"M={M:5d} reset={not args.no_reset}  stock {s['a_us_median']:7.2f}us  "
              f"{name:11s} {s['b_us_median']:7.2f}us   worst={s['speedup_worst']:.4f}  "
              f"pooled={s['speedup_pooled']:.4f}  series={s['speedup_per_series']}")
    report["shapes"][str(M)] = shape
    print()
    del graphs
    torch.cuda.empty_cache()

Path(HERE / f"variant_ab_graph{'_noreset' if args.no_reset else ''}.json").write_text(
    json.dumps(report, indent=2))
