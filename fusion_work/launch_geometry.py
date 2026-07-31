"""Gate §2.5: launch geometry of every kernel in both arms, from CUPTI.

Also answers the 3 -> 1 feasibility question by measurement rather than
assertion: if the GEMM runs many CTAs, folding the norm into its prologue would
force every CTA to redo the RMS row reduction over the whole K, because the
reduction is grid-wide and the GEMM has no grid-wide barrier.
"""
from __future__ import annotations

import bisect
import json
import sys
from pathlib import Path

import torch
from cupti import cupti

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "testbench"))
sys.path.insert(0, str(HERE))

from harness import glm52_ops as ops  # noqa: E402
from measure_region import capture, load_candidate, pack_w_scale  # noqa: E402
import identity as ident  # noqa: E402

import deep_gemm  # noqa: E402
from sgl_kernel import fused_add_rmsnorm  # noqa: E402
from sglang.srt.layers.quantization.fp8_kernel import (  # noqa: E402
    sglang_per_token_group_quant_fp8,
)

OP, PHASE = "norm_quant_qkv", "decode"


def geometry(fn, setup, warmup=5):
    launches, kern = [], []

    def req():
        return 8 * 1024 * 1024, 0

    def done(acts):
        for a in acts:
            if a.kind == cupti.ActivityKind.CONCURRENT_KERNEL:
                kern.append(dict(
                    name=a.name, corr=a.correlation_id,
                    grid=[a.grid_x, a.grid_y, a.grid_z],
                    block=[a.block_x, a.block_y, a.block_z],
                    static_smem=getattr(a, "static_shared_memory", None),
                    dynamic_smem=getattr(a, "dynamic_shared_memory", None),
                    registers=getattr(a, "registers_per_thread", None),
                    dur_us=(a.end - a.start) / 1e3, start=a.start))
            elif a.kind in (cupti.ActivityKind.RUNTIME, cupti.ActivityKind.DRIVER):
                launches.append((a.start, a.correlation_id))

    torch.cuda.synchronize()
    for _ in range(warmup):
        setup(); fn()
    torch.cuda.synchronize()
    kinds = (cupti.ActivityKind.RUNTIME, cupti.ActivityKind.CONCURRENT_KERNEL,
             cupti.ActivityKind.DRIVER)
    for k in kinds:
        cupti.activity_enable(k)
    cupti.activity_register_callbacks(req, lambda *a: done(a[-1]))
    torch.cuda.synchronize()
    setup()
    s = cupti.get_timestamp(); fn(); e = cupti.get_timestamp()
    torch.cuda.synchronize()
    cupti.activity_flush_all(0)
    for k in kinds:
        cupti.activity_disable(k)
    cupti.finalize()

    launches.sort(key=lambda x: x[0])
    st = [l[0] for l in launches]
    corr = {launches[i][1] for i in range(bisect.bisect_left(st, s),
                                          bisect.bisect_right(st, e))}
    rows = sorted((k for k in kern if k["corr"] in corr), key=lambda k: k["start"])
    for k in rows:
        k.pop("start"); k.pop("corr")
        k["ctas"] = k["grid"][0] * k["grid"][1] * k["grid"][2]
        k["threads_per_cta"] = k["block"][0] * k["block"][1] * k["block"][2]
    return rows


def main():
    cand = load_candidate("cand_fused")
    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    out = {"gpu": props.name, "sms": props.multi_processor_count,
           "l2_bytes": props.L2_cache_size,
           "artifact_identity": ident.artifact_identity(cand._BUILD),
           "shapes": {}}
    print(f"{props.name}: {props.multi_processor_count} SMs, "
          f"L2 {props.L2_cache_size/2**20:.0f} MiB")

    for M in (16, 32):
        inp = ops.build_inputs(OP, PHASE, M, device=dev)
        h, r = inp["hidden"], inp["residual"]
        h0, r0 = inp["_hidden0"], inp["_residual0"]

        def restore():
            h.copy_(h0); r.copy_(r0)

        wsp = pack_w_scale(inp["w_scale"], inp["N"], inp["K"])

        def stock():
            fused_add_rmsnorm(h, r, inp["norm_weight"], inp["eps"])
            q, s = sglang_per_token_group_quant_fp8(
                h, inp["group_size"], column_major_scales=True,
                scale_tma_aligned=True, scale_ue8m0=True)
            deep_gemm.fp8_gemm_nt((q, s), (inp["w_fp8"], inp["w_scale"]), inp["out"])

        def candr():
            cand.run(inp)

        def prod():
            fused_add_rmsnorm(h, r, inp["norm_weight"], inp["eps"])
            q, s = sglang_per_token_group_quant_fp8(
                h, inp["group_size"], column_major_scales=True,
                scale_tma_aligned=True, scale_ue8m0=True)
            deep_gemm.fp8_gemm_nt((q, s), (inp["w_fp8"], wsp), inp["out"])

        arms = {}
        for nm, fn in (("stock_harness_ref", stock), ("candidate", candr),
                       ("stock_production", prod)):
            g = capture(fn)
            rows = geometry(g.replay, restore)
            arms[nm] = rows
            print(f"\n--- M={M} {nm} ---")
            for k in rows:
                print(f"  grid={str(k['grid']):16s} block={str(k['block']):14s} "
                      f"ctas={k['ctas']:4d} thr={k['threads_per_cta']:4d} "
                      f"regs={k['registers']} dsmem={k['dynamic_smem']} "
                      f"{k['dur_us']:6.2f}us  {k['name'][:52]}")
            del g
            torch.cuda.empty_cache()
        out["shapes"][M] = arms

    dst = Path("/home/qinhaiyan/glm52-fusion-goal-runs/tasks/norm_quant_qkv_decode/"
               "evidence/07_launch_geometry.json")
    dst.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {dst}")


if __name__ == "__main__":
    main()
