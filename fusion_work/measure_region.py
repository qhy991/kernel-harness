"""Gate §2.3: paired-interleaved CUDA-graph containing-region A/B.

Two denominators are reported, deliberately:

  * ``harness_ref`` — glm52_ops.reference verbatim.  This is what the harness
    gate divides by, so it is what §2.3's 1.15x is defined against.
  * ``production`` — the same three ops, but with the weight scale already in
    the packed int32 UE8M0 MN-major layout that SGLang stores on the weight at
    load time.  The step-0/1 audits found the harness reference re-derives that
    layout on *every call* (4 ATen kernels + deep_gemm's pack kernel, 10.6 us of
    a 29.5 us region), which production does exactly once.  Reporting only the
    harness number would credit a candidate with removing a cost production
    does not pay.

A candidate is timed against both.  The honest headline is the production one.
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
REPO = HERE.parent
sys.path.insert(0, str(REPO / "testbench"))
sys.path.insert(0, str(HERE))

from harness import glm52_ops as ops  # noqa: E402
import graph_ab  # noqa: E402
import identity as ident  # noqa: E402

import deep_gemm  # noqa: E402
from sgl_kernel import fused_add_rmsnorm  # noqa: E402
from sglang.srt.layers.quantization.fp8_kernel import (  # noqa: E402
    sglang_per_token_group_quant_fp8,
)

OP, PHASE = "norm_quant_qkv", "decode"


def load_candidate(path: str):
    p = Path(path)
    if p.is_dir():
        p = p / "candidate.py"
    sys.path.insert(0, str(p.parent))
    spec = importlib.util.spec_from_file_location("glm52_candidate", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pack_w_scale(w_scale, N, K):
    """The packed int32 UE8M0 MN-major weight scale, i.e. what SGLang keeps on
    the weight after `process_weights_after_loading`.  Built once, outside every
    timed window — that is the whole point of the production denominator."""
    n_blk, k_blk = w_scale.shape
    rows = torch.arange(N, device=w_scale.device) // 128
    sf = w_scale.index_select(0, rows)
    e = (sf.view(torch.int32) >> 23).to(torch.int32)
    kp = (k_blk + 3) // 4
    if kp * 4 - k_blk:
        e = torch.cat([e, torch.zeros(N, kp * 4 - k_blk, dtype=torch.int32,
                                      device=e.device)], 1)
    packed = e[:, 0::4] | (e[:, 1::4] << 8) | (e[:, 2::4] << 16) | (e[:, 3::4] << 24)
    aligned_n = (N + 3) // 4 * 4
    buf = torch.zeros((kp, aligned_n), dtype=torch.int32, device=e.device)
    buf[:, :N] = packed.t()
    return buf.t()[:N, :]


def capture(fn, warm=3, pool=None):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warm):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    kw = {"pool": pool} if pool is not None else {}
    with torch.cuda.graph(g, **kw):
        fn()
    torch.cuda.synchronize()
    return g


def combine(series: list[dict]) -> dict:
    """Worst of the four readings, across series and pooled over all series."""
    keys = ("pooled", "order_balanced", "ab_median", "ba_median")
    per = {k: [s["readings"][k] for s in series] for k in keys}
    med = {k: round(statistics.median(v), 4) for k, v in per.items()}
    return dict(per_series={k: [round(x, 4) for x in v] for k, v in per.items()},
                series_median=med, worst_reading=round(min(med.values()), 4),
                worst_series_reading=round(min(min(v) for v in per.values()), 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--series", type=int, default=3)
    ap.add_argument("--rep", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--tag", default="cand")
    args = ap.parse_args()

    cand = load_candidate(args.candidate)
    dev = torch.device("cuda:0")
    report = {"candidate": str(Path(args.candidate).resolve()),
              "gpu": torch.cuda.get_device_name(0),
              "series": args.series, "rep_per_series": args.rep,
              "protocol": ("per index: restore in-place inputs (untimed), flush L2 "
                           "(untimed), CUPTI span over exactly one graph.replay(); "
                           "A/B order alternates per index; capture order balanced "
                           "A,B,B,A; ratio formed per index"),
              "shapes": {}}

    build_dir = getattr(cand, "_BUILD", None)
    if build_dir:
        report["artifact_identity"] = ident.artifact_identity(build_dir)

    for M in (16, 32):
        inp = ops.build_inputs(OP, PHASE, M, device=dev)
        h, r = inp["hidden"], inp["residual"]
        h0, r0 = inp["_hidden0"], inp["_residual0"]

        def restore():
            h.copy_(h0)
            r.copy_(r0)

        wsp = pack_w_scale(inp["w_scale"], inp["N"], inp["K"])

        def ref_harness():
            fused_add_rmsnorm(h, r, inp["norm_weight"], inp["eps"])
            q, s = sglang_per_token_group_quant_fp8(
                h, inp["group_size"], column_major_scales=True,
                scale_tma_aligned=True, scale_ue8m0=True)
            deep_gemm.fp8_gemm_nt((q, s), (inp["w_fp8"], inp["w_scale"]), inp["out"])

        def ref_prod():
            fused_add_rmsnorm(h, r, inp["norm_weight"], inp["eps"])
            q, s = sglang_per_token_group_quant_fp8(
                h, inp["group_size"], column_major_scales=True,
                scale_tma_aligned=True, scale_ue8m0=True)
            deep_gemm.fp8_gemm_nt((q, s), (inp["w_fp8"], wsp), inp["out"])

        def cand_harness():
            cand.run(inp)

        # candidate against the production denominator: same candidate fusion,
        # but the GEMM gets the pre-packed weight scale, so both arms pay the
        # same (zero) weight-scale cost and only the fusion is being measured.
        has_prod = hasattr(cand, "run_with_w_scale")

        def cand_prod():
            cand.run_with_w_scale(inp, wsp)

        arms = {"ref_harness": ref_harness, "cand_harness": cand_harness,
                "ref_prod": ref_prod}
        if has_prod:
            arms["cand_prod"] = cand_prod

        # Capture order balanced: A,B,B,A  (memory: the 3rd capture of the same
        # callable replays ~0.7% slower, so each pair mixes an early and a late
        # capture).
        gA1 = capture(ref_harness)
        gB1 = capture(cand_harness)
        gB2 = capture(cand_harness)
        gA2 = capture(ref_harness)
        pA1 = capture(ref_prod)
        pB1 = capture(cand_prod) if has_prod else None
        pB2 = capture(cand_prod) if has_prod else None
        pA2 = capture(ref_prod)

        node_counts = {}
        for nm, g in (("ref_harness", gA1), ("cand_harness", gB1),
                      ("ref_prod", pA1), ("cand_prod", pB1)):
            if g is None:
                continue
            ks, span = graph_ab.enumerate_kernels(g.replay, setup=restore)
            node_counts[nm] = dict(nodes=len(ks), span_us=round(span, 3),
                                   kernels=[k["name"][:60] for k in ks],
                                   per_kernel_us=[round(k["dur_us"], 3) for k in ks])

        res = {}
        for label, (a1, b1, b2, a2) in (
                ("vs_harness_ref", (gA1, gB1, gB2, gA2)),
                ("vs_production", (pA1, pB1, pB2, pA2))):
            if b1 is None:
                continue
            series = []
            abs_us = []
            for i in range(args.series):
                # pair (early A, late B) and (late A, early B) alternately
                fa, fb = ((a1, b2) if i % 2 == 0 else (a2, b1))
                ta, tb, order = graph_ab.paired_cupti_spans(
                    fa.replay, fb.replay, setup=restore,
                    warmup=args.warmup, rep=args.rep)
                rep_ = graph_ab.paired_report(ta, tb, order)
                series.append(rep_)
                abs_us.append((rep_["a_median_us"], rep_["b_median_us"]))
            res[label] = dict(combined=combine(series), series=series,
                              abs_us=abs_us)
            c = res[label]["combined"]
            am = statistics.median([x[0] for x in abs_us])
            bm = statistics.median([x[1] for x in abs_us])
            print(f"M={M:3d} {label:16s} ref={am:7.3f}us cand={bm:7.3f}us  "
                  f"readings={c['series_median']}  WORST={c['worst_reading']}x")

        report["shapes"][M] = dict(nodes=node_counts, results=res)
        del gA1, gB1, gB2, gA2, pA1, pB1, pB2, pA2
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    dst = Path("/home/qinhaiyan/glm52-fusion-goal-runs/tasks/norm_quant_qkv_decode/"
               f"evidence/graph_region_{args.tag}.json")
    dst.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {dst}")


if __name__ == "__main__":
    main()
