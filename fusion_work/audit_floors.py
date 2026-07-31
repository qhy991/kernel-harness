"""Step 1: per-stage floors, and the production-faithful denominator.

The step-0 audit found the "3-kernel region" is really SEVEN kernels, and that
only 13.6 of 28.3 us is the GEMM.  Four of the seven belong to
``deep_gemm.fp8_gemm_nt``'s handling of the *weight* scale: the harness hands it
an fp32 (ceil(N/128), K/128) block-scale tensor, so every call re-derives the
packed UE8M0 MN-major layout (arange -> integer div -> row gather -> pack).
SGLang production stores that packed tensor on the weight at load time
(`fp8_utils.py` unpack helper documents the (N, K//block_k//4) int32 layout), so
those four kernels are a *harness* cost, not a production one.

This script measures, per shape:
  * every stage in isolation, under graph replay (the mode production uses);
  * the production-faithful region: same three ops, but with the weight scale
    already packed, i.e. what `deepgemm_w8a8_block_fp8_linear_with_fallback`
    actually submits;
  * the launch floor: a do-nothing Triton kernel, so "how much of the 4.29 us
    norm is irreducible" is answered by measurement, not assumption.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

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


@triton.jit
def _nop_kernel(p):
    tl.store(p + tl.program_id(0), 0)


def pack_w_scale_reference(w_scale, N, K):
    """Reference construction of the packed UE8M0 weight scale, in torch.

    Mirrors what deep_gemm's transform does internally: expand each 128-row
    block scale to its 128 rows (MN-major), then pack 4 consecutive K-group
    exponents into one int32.  Used only to *check* a fast kernel, never timed
    as a candidate.
    """
    n_blk, k_blk = w_scale.shape                      # (ceil(N/128), K/128)
    rows = torch.arange(N, device=w_scale.device) // 128
    sf = w_scale.index_select(0, rows)                # (N, k_blk) fp32, pow2
    e = (sf.view(torch.int32) >> 23).to(torch.int32)  # ue8m0 exponent byte
    kp = (k_blk + 3) // 4
    pad = kp * 4 - k_blk
    if pad:
        e = torch.cat([e, torch.zeros(N, pad, dtype=torch.int32, device=e.device)], 1)
    packed = (e[:, 0::4] | (e[:, 1::4] << 8) | (e[:, 2::4] << 16) | (e[:, 3::4] << 24))
    aligned_n = (N + 3) // 4 * 4
    out = torch.zeros((kp, aligned_n), dtype=torch.int32, device=e.device)
    out[:, :N] = packed.t()
    return out.t()[:N, :]                             # MN-major view, stride(0)==1


def capture(fn, warm=3):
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


def main():
    dev = torch.device("cuda:0")
    report = {}
    nop_p = torch.zeros(8, dtype=torch.int32, device=dev)

    for M in (16, 32):
        inp = ops.build_inputs(OP, PHASE, M, device=dev)
        N, K = inp["N"], inp["K"]
        h, r = inp["hidden"], inp["residual"]
        h0, r0 = inp["_hidden0"], inp["_residual0"]

        def restore():
            h.copy_(h0)
            r.copy_(r0)

        # ---- does fp8_gemm_nt accept an already-packed int32 weight scale? ----
        restore()
        fused_add_rmsnorm(h, r, inp["norm_weight"], inp["eps"])
        xq, xs = sglang_per_token_group_quant_fp8(
            h, inp["group_size"], column_major_scales=True,
            scale_tma_aligned=True, scale_ue8m0=True)
        xq, xs = xq.clone(), xs.clone()
        ref_out = torch.empty_like(inp["out"])
        deep_gemm.fp8_gemm_nt((xq, xs), (inp["w_fp8"], inp["w_scale"]), ref_out)

        wsp = pack_w_scale_reference(inp["w_scale"], N, K)
        packed_out = torch.empty_like(inp["out"])
        packed_ok, packed_err = True, None
        try:
            deep_gemm.fp8_gemm_nt((xq, xs), (inp["w_fp8"], wsp), packed_out)
            d = ops.calc_diff(packed_out, ref_out)
            packed_ok = d < 1e-12
            packed_err = d
        except Exception as exc:
            packed_ok, packed_err = False, f"{type(exc).__name__}: {exc}"[:200]
        print(f"M={M}: packed-w_scale accepted by fp8_gemm_nt = {packed_ok} "
              f"(calc_diff vs f32-scale path = {packed_err})")
        restore()

        stages = {
            "nop_launch": lambda: _nop_kernel[(1,)](nop_p),
            "norm_only": lambda: fused_add_rmsnorm(h, r, inp["norm_weight"], inp["eps"]),
            "quant_only": lambda: sglang_per_token_group_quant_fp8(
                h, inp["group_size"], column_major_scales=True,
                scale_tma_aligned=True, scale_ue8m0=True),
            "gemm_f32ws": lambda: deep_gemm.fp8_gemm_nt(
                (xq, xs), (inp["w_fp8"], inp["w_scale"]), inp["out"]),
            "gemm_packedws": lambda: deep_gemm.fp8_gemm_nt(
                (xq, xs), (inp["w_fp8"], wsp), inp["out"]),
        }

        def prod_region():
            fused_add_rmsnorm(h, r, inp["norm_weight"], inp["eps"])
            q, s = sglang_per_token_group_quant_fp8(
                h, inp["group_size"], column_major_scales=True,
                scale_tma_aligned=True, scale_ue8m0=True)
            deep_gemm.fp8_gemm_nt((q, s), (inp["w_fp8"], wsp), inp["out"])

        def harness_region():
            fused_add_rmsnorm(h, r, inp["norm_weight"], inp["eps"])
            q, s = sglang_per_token_group_quant_fp8(
                h, inp["group_size"], column_major_scales=True,
                scale_tma_aligned=True, scale_ue8m0=True)
            deep_gemm.fp8_gemm_nt((q, s), (inp["w_fp8"], inp["w_scale"]), inp["out"])

        stages["region_harness_ref"] = harness_region
        stages["region_production"] = prod_region

        rows = {}
        graphs = {}
        for name, fn in stages.items():
            graphs[name] = capture(fn)
        for name in stages:
            ks, span = graph_ab.enumerate_kernels(graphs[name].replay, setup=restore)
            # 3 series of paired spans against the nop, purely to get a stable median
            ta, tb, order = graph_ab.paired_cupti_spans(
                graphs["nop_launch"].replay, graphs[name].replay,
                setup=restore, warmup=15, rep=40)
            rep = graph_ab.paired_report(ta, tb, order)
            rows[name] = dict(nodes=len(ks), span_us=round(span, 3),
                              kern_sum_us=round(sum(k["dur_us"] for k in ks), 3),
                              median_us=rep["b_median_us"],
                              nop_median_us=rep["a_median_us"])
            print(f"  M={M} {name:22s} nodes={len(ks):2d}  "
                  f"median={rep['b_median_us']:8.3f} us  span={span:8.3f} us")

        hr, pr = rows["region_harness_ref"]["median_us"], rows["region_production"]["median_us"]
        print(f"  M={M} harness-ref region {hr:.3f} us  vs  production region {pr:.3f} us"
              f"   -> harness reference is {hr/pr:.3f}x SLOWER than production")
        report[M] = dict(stages=rows, packed_w_scale_accepted=bool(packed_ok),
                         packed_w_scale_calc_diff=packed_err if not isinstance(packed_err, str) else None,
                         harness_over_production=round(hr / pr, 4))
        del graphs
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    dst = Path("/home/qinhaiyan/glm52-fusion-goal-runs/tasks/norm_quant_qkv_decode/"
               "evidence/01_stage_floors.json")
    dst.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {dst}")


if __name__ == "__main__":
    main()
