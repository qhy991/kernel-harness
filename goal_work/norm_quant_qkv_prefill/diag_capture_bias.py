"""Diagnose the 4.3% null between two captures of the IDENTICAL stock callable.

Hypothesis: the stock region allocates x_fp8 / x_scale *inside* the captured
region, so each capture gets its own graph-private pool at a different address —
the "provider arms must share one workspace set" placement term. gemm_only
allocates nothing inside, so if its null is ~1.000 while stock's is not, the
allocation is the cause and the fix is to hold the placement fixed, not to
inflate the gate.

Captures 4 copies of each callable and times all 4 against capture #0.
"""
from __future__ import annotations

import importlib.util
import statistics
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import graph_ab as gab  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ops = _load("_glm52_ops", REPO / "testbench/harness/glm52_ops.py")

M = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
device = torch.device("cuda:0")
flush = gab.L2Flusher(device)

from sgl_kernel import fused_add_rmsnorm  # noqa: E402
from sglang.srt.layers.quantization.fp8_kernel import (  # noqa: E402
    sglang_per_token_group_quant_fp8)
import deep_gemm  # noqa: E402

inputs = ops.build_inputs("norm_quant_qkv", "prefill", M, ops.DEFAULT_S, device, 0)
hidden, residual, w = inputs["hidden"], inputs["residual"], inputs["norm_weight"]
eps, gs, out = inputs["eps"], inputs["group_size"], inputs["out"]
w_fp8, w_scale = inputs["w_fp8"], inputs["w_scale"]

hp = hidden.clone()
fused_add_rmsnorm(hp, residual.clone(), w, eps)
x_fp8, x_scale = sglang_per_token_group_quant_fp8(
    hp, gs, column_major_scales=True, scale_tma_aligned=True, scale_ue8m0=True)
x_fp8, x_scale = x_fp8.clone(), x_scale.clone()
torch.cuda.synchronize()


def stock():
    fused_add_rmsnorm(hidden, residual, w, eps)
    q, s = sglang_per_token_group_quant_fp8(
        hidden, gs, column_major_scales=True, scale_tma_aligned=True, scale_ue8m0=True)
    deep_gemm.fp8_gemm_nt((q, s), (w_fp8, w_scale), out)




def gemm_only():
    deep_gemm.fp8_gemm_nt((x_fp8, x_scale), (w_fp8, w_scale), out)


def norm_only():
    fused_add_rmsnorm(hidden, residual, w, eps)


for label, fn in (("stock", stock), ("gemm_only", gemm_only), ("norm_only", norm_only)):
    gs_list = [gab.capture(fn) for _ in range(4)]
    torch.cuda.synchronize()
    meds = []
    for i, g in enumerate(gs_list):
        r = gab.paired_ab(gs_list[0], g, "cap0", f"cap{i}", flush=flush,
                          series=3, pairs=8)
        s = r.summary()
        meds.append(s["b_us_median"])
        print(f"{label:10s} cap{i}: {s['b_us_median']:8.3f}us   "
              f"cap0/cap{i} = {s['speedup_paired_median']:.4f}   "
              f"spread={s['spread_b']:.3f}")
    print(f"{label:10s} spread across captures: "
          f"{max(meds)/min(meds):.4f}  (meds {[round(m,2) for m in meds]})\n")
    del gs_list
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
