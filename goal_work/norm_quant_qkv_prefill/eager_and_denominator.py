"""Two closing measurements.

(1) EAGER GATE, under the harness's own protocol (CUPTI cold-L2 device-kernel
    SPAN, inputs cloned per iteration outside the window). The harness itself
    never reports these numbers for this candidate because it stops at the
    correctness layer, but the plan's central warning is about the eager/graph
    divergence, so the eager number is worth having next to the graph number.

(2) PRODUCTION DENOMINATOR. The node census shows 4 of the stock region's 7
    kernels are deep_gemm's per-call fp32->ue8m0 WEIGHT-scale repack, which
    production hoists to load time. Those 4 nodes sit in BOTH arms, so they
    inflate numerator and denominator alike and DEFLATE the measured ratio.
    Passing an already-packed weight scale removes them and shows what the
    speedup is against a production-shaped region.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

import graph_ab as gab                                 # noqa: E402
from variants import run_variant                       # noqa: E402
from fused_nq import make_scale_buffers, split_groups  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ops = _load("_glm52_ops", REPO / "testbench/harness/glm52_ops.py")
tb_timing = _load("_tb_timing", REPO / "testbench/harness/timing.py")

from sgl_kernel import fused_add_rmsnorm                                # noqa: E402
from sglang.srt.layers.quantization.fp8_kernel import (                 # noqa: E402
    sglang_per_token_group_quant_fp8)
import deep_gemm                                                        # noqa: E402

device = torch.device("cuda:0")
flush = gab.L2Flusher(device)
rep = {"eager": {}, "denominator": {}}


def clone_inputs(d):
    return {k: (v.clone() if torch.is_tensor(v) else v) for k, v in d.items()}


print("── (1) eager gate, harness protocol (CUPTI cold-L2 span, cloned inputs) ──")
geo = []
for M in (1024, 2048, 4096):
    inputs = ops.build_inputs("norm_quant_qkv", "prefill", M, ops.DEFAULT_S, device, 0)
    K = inputs["K"]
    ng0, ng1 = split_groups(K // 128)

    def ref_fn(inp):
        return ops.reference("norm_quant_qkv", "prefill", inp)

    def cand_fn(inp):
        hidden, residual = inp["hidden"], inp["residual"]
        m, k = hidden.shape
        xq = torch.empty((m, k), device=hidden.device, dtype=torch.float8_e4m3fn)
        sb, sv = make_scale_buffers(m, k, hidden.device)
        run_variant(hidden, residual, inp["norm_weight"], inp["eps"], xq, sb, sv,
                    ng0, ng1, wmode=1, pack=1, num_warps=4)
        o = inp["out"]
        deep_gemm.fp8_gemm_nt((xq, sv), (inp["w_fp8"], inp["w_scale"]), o)
        return o, residual

    setup = lambda: clone_inputs(inputs)          # noqa: E731
    c = tb_timing.time_runnable(cand_fn, setup=setup, warmup=3, rep=30,
                                device=device) * 1e3
    r = tb_timing.time_runnable(ref_fn, setup=setup, warmup=3, rep=30,
                                device=device) * 1e3
    geo.append(r / c)
    rep["eager"][str(M)] = {"reference_us": round(r, 3), "candidate_us": round(c, 3),
                            "speedup": round(r / c, 4)}
    print(f"  M={M:5d}  ref {r:8.2f}us  cand {c:8.2f}us  eager speedup {r/c:.4f}")
g = (geo[0] * geo[1] * geo[2]) ** (1 / 3)
rep["eager"]["geomean_speedup"] = round(g, 4)
print(f"  geomean eager speedup = {g:.4f}   (plan gate: >= 1.12)")

print("\n── (2) production denominator: weight scale pre-packed ──")
for M in (1024, 4096):
    inputs = ops.build_inputs("norm_quant_qkv", "prefill", M, ops.DEFAULT_S, device, 0)
    K = inputs["K"]
    hid, res, w = inputs["hidden"], inputs["residual"], inputs["norm_weight"]
    h0, r0 = inputs["_hidden0"], inputs["_residual0"]
    eps, gsz, out = inputs["eps"], inputs["group_size"], inputs["out"]
    w_fp8, w_scale = inputs["w_fp8"], inputs["w_scale"]
    ng0, ng1 = split_groups(K // 128)
    x_fp8 = torch.empty((M, K), device=device, dtype=torch.float8_e4m3fn)
    s_base, s_view = make_scale_buffers(M, K, device)

    # deep_gemm's own helper for the hoisted (load-time) weight-scale layout
    packed = None
    for name in ("get_mn_major_tma_aligned_packed_ue8m0_tensor",
                 "transform_sf_into_required_layout"):
        fn = getattr(deep_gemm, name, None)
        if fn is not None:
            try:
                packed = fn(w_scale)
                break
            except Exception:
                packed = None
    if packed is None:
        print(f"  M={M}: no deep_gemm pre-pack helper found; skipping")
        continue

    def reset():
        hid.copy_(h0)
        res.copy_(r0)

    def stock_packed():
        fused_add_rmsnorm(hid, res, w, eps)
        q, s = sglang_per_token_group_quant_fp8(
            hid, gsz, column_major_scales=True, scale_tma_aligned=True,
            scale_ue8m0=True)
        deep_gemm.fp8_gemm_nt((q, s), (w_fp8, packed), out)

    def cand_packed():
        run_variant(hid, res, w, eps, x_fp8, s_base, s_view, ng0, ng1,
                    wmode=1, pack=1, num_warps=4)
        deep_gemm.fp8_gemm_nt((x_fp8, s_view), (w_fp8, packed), out)

    try:
        ga, gb = gab.capture(stock_packed), gab.capture(cand_packed)
    except Exception as exc:
        print(f"  M={M}: pre-packed scale rejected by fp8_gemm_nt "
              f"({type(exc).__name__}: {str(exc)[:80]})")
        continue
    r = gab.paired_ab_cupti(ga, gb, "stock_packed", "cand_packed", flush=flush,
                            series=3, pairs=8, reset=reset)
    s = r.summary()
    rep["denominator"][str(M)] = s
    print(f"  M={M:5d}  stock {s['a_us_median']:7.2f} -> cand {s['b_us_median']:7.2f}us   "
          f"worst={s['speedup_worst']:.4f} pooled={s['speedup_pooled']:.4f}")

(HERE / "eager_and_denominator.json").write_text(json.dumps(rep, indent=2))
print(f"\nwrote {HERE/'eager_and_denominator.json'}")
