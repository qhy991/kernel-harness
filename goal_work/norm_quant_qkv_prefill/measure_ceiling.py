"""Step 0 — measure the region ceiling BEFORE building anything.

"No kernel beats not running at all": delete the norm+quant from the captured
graph and time what is left. That single control bounds every candidate this
task can ever produce, and it costs one lease-minute.

Arms, all captured into CUDA graphs sharing one workspace set:

  stock        fused_add_rmsnorm -> sglang_per_token_group_quant_fp8(ue8m0)
               -> deep_gemm.fp8_gemm_nt              (== production == reference)
  stock_null   a second capture of the identical callable — the noise floor
  gemm_only    deep_gemm.fp8_gemm_nt alone on pre-quantised inputs
               (norm+quant DELETED -> the absolute region ceiling)
  nq_only      fused_add_rmsnorm -> quant, GEMM deleted
  norm_only    fused_add_rmsnorm alone
  quant_only   sglang_per_token_group_quant_fp8(ue8m0) alone

Usage:  CUDA_VISIBLE_DEVICES=2 .venv/bin/python measure_ceiling.py [--M 1024 2048 4096]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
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


def bandwidth_probe(device, nbytes=int(512e6)) -> float:
    """Independent streaming rate: a >L2 copy, so the roofline denominator does
    not come from dividing a kernel's own bytes by its own achieved bandwidth."""
    n = nbytes // 2
    src = torch.empty(n, dtype=torch.bfloat16, device=device)
    dst = torch.empty(n, dtype=torch.bfloat16, device=device)
    for _ in range(5):
        dst.copy_(src)
    torch.cuda.synchronize()
    ts = []
    for _ in range(20):
        s, e = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        s.record()
        dst.copy_(src)
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    ms = statistics.median(ts)
    return (2 * n * 2) / (ms * 1e-3)  # read+write bytes / s


def build_arms(M, device):
    from sgl_kernel import fused_add_rmsnorm
    from sglang.srt.layers.quantization.fp8_kernel import (
        sglang_per_token_group_quant_fp8)
    import deep_gemm

    inputs = ops.build_inputs("norm_quant_qkv", "prefill", M, ops.DEFAULT_S, device, 0)
    hidden, residual = inputs["hidden"], inputs["residual"]
    w = inputs["norm_weight"]
    eps, gs = inputs["eps"], inputs["group_size"]
    out = inputs["out"]
    w_fp8, w_scale = inputs["w_fp8"], inputs["w_scale"]

    # One shared workspace set, allocated once, before any capture.
    h_probe = hidden.clone()
    fused_add_rmsnorm(h_probe, residual.clone(), w, eps)
    x_fp8, x_scale = sglang_per_token_group_quant_fp8(
        h_probe, gs, column_major_scales=True, scale_tma_aligned=True,
        scale_ue8m0=True)
    x_fp8 = x_fp8.clone()
    x_scale = x_scale.clone()
    torch.cuda.synchronize()

    def stock():
        fused_add_rmsnorm(hidden, residual, w, eps)
        q, s = sglang_per_token_group_quant_fp8(
            hidden, gs, column_major_scales=True, scale_tma_aligned=True,
            scale_ue8m0=True)
        deep_gemm.fp8_gemm_nt((q, s), (w_fp8, w_scale), out)
        return out, residual

    def gemm_only():
        deep_gemm.fp8_gemm_nt((x_fp8, x_scale), (w_fp8, w_scale), out)
        return out

    def nq_only():
        fused_add_rmsnorm(hidden, residual, w, eps)
        return sglang_per_token_group_quant_fp8(
            hidden, gs, column_major_scales=True, scale_tma_aligned=True,
            scale_ue8m0=True)

    def norm_only():
        fused_add_rmsnorm(hidden, residual, w, eps)
        return hidden

    def quant_only():
        return sglang_per_token_group_quant_fp8(
            hidden, gs, column_major_scales=True, scale_tma_aligned=True,
            scale_ue8m0=True)

    return inputs, dict(stock=stock, stock_null=stock, gemm_only=gemm_only,
                        nq_only=nq_only, norm_only=norm_only, quant_only=quant_only)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--M", type=int, nargs="+", default=[1024, 2048, 4096])
    ap.add_argument("--series", type=int, default=4)
    ap.add_argument("--pairs", type=int, default=10)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    report = {
        "gpu": props.name, "sms": props.multi_processor_count,
        "l2_bytes": props.L2_cache_size,
        "torch": torch.__version__,
        "protocol": "cuda-graph replay, cold L2, paired interleaved AB/BA, "
                    "worst of {pooled, paired-median, AB, BA, order-balanced, worst-series}",
        "shapes": {},
    }
    flush = gab.L2Flusher(device)
    report["stream_bw_bytes_per_s"] = bandwidth_probe(device)
    print(f"[bw probe] {report['stream_bw_bytes_per_s']/1e12:.3f} TB/s "
          f"(read+write, >L2 bf16 copy)")

    for M in args.M:
        inputs, arms = build_arms(M, device)
        K, N = inputs["K"], inputs["N"]
        graphs = {}
        # Capture order matters; capture stock first, its null last, so the null
        # measures the SAME positional handicap the candidate arms carry.
        for name in ("stock", "gemm_only", "nq_only", "norm_only", "quant_only",
                     "stock_null"):
            graphs[name] = gab.capture(arms[name])
        torch.cuda.synchronize()

        shape = {"M": M, "K": K, "N": N}
        for name in ("stock_null", "gemm_only", "nq_only", "norm_only", "quant_only"):
            r = gab.paired_ab(graphs["stock"], graphs[name], "stock", name,
                              flush=flush, series=args.series, pairs=args.pairs)
            s = r.summary()
            shape[name] = s
            print(f"M={M:5d} stock {s['a_us_median']:8.2f}us  {name:11s} "
                  f"{s['b_us_median']:8.2f}us  ratio_worst={s['speedup_worst']:.4f}  "
                  f"spread a={s['spread_a']:.3f} b={s['spread_b']:.3f}")

        stock_us = shape["stock_null"]["a_us_median"]
        ceil_us = shape["gemm_only"]["b_us_median"]
        shape["stock_us"] = stock_us
        shape["ceiling_us_gemm_only"] = ceil_us
        shape["ceiling_speedup"] = round(stock_us / ceil_us, 4)
        shape["norm_quant_share"] = round((stock_us - ceil_us) / stock_us, 4)
        print(f"M={M:5d}  CEILING (norm+quant deleted) = "
              f"{shape['ceiling_speedup']:.3f}x   "
              f"norm+quant share of region = {100*shape['norm_quant_share']:.1f}%")
        report["shapes"][str(M)] = shape
        del graphs
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    txt = json.dumps(report, indent=2)
    if args.out:
        Path(args.out).write_text(txt)
        print(f"\nwrote {args.out}")
    else:
        print(txt)


if __name__ == "__main__":
    main()
