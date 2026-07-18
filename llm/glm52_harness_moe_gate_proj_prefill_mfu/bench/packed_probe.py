"""EVIDENCE-ONLY probe of the packed-ue8m0 path (NOT a shippable candidate).

The packed-ue8m0 production path must not be shipped as a "win" (it changes the
frozen f32-block-scale problem, not the kernel). This probe exists purely to measure the main-GEMM ceiling: how fast
the masked GEMM runs when the f32->ue8m0 scale-pack is done ONCE up front (via
get_mn_major_tma_aligned_packed_ue8m0_tensor) and passed with
disable_ue8m0_cast=True, vs the frozen f32 reference. It quantifies how much of
the baseline is the internal scale-pack overhead. Correctness is still checked.
"""
from __future__ import annotations

import sys

import torch
import deep_gemm
from deep_gemm.utils.layout import (
    get_mn_major_tma_aligned_tensor,
    get_mn_major_tma_aligned_packed_ue8m0_tensor,
)

import common as C
from glm52_ops import compare, poison, reference


def pack_scales(inputs):
    """Pre-pack per-expert scales into MN-major TMA-aligned packed ue8m0 int32."""
    E = inputs["x_fp8"].shape[0]
    xs, ws = inputs["x_scale"], inputs["w_scale"]
    xs_p = torch.stack([get_mn_major_tma_aligned_packed_ue8m0_tensor(xs[e]) for e in range(E)])
    ws_p = torch.stack([get_mn_major_tma_aligned_packed_ue8m0_tensor(ws[e]) for e in range(E)])
    return xs_p, ws_p


def run_packed(inputs):
    out = inputs["out"]
    xs_p, ws_p = pack_scales(inputs)  # timed, in-window
    deep_gemm.fp8_m_grouped_gemm_nt_masked(
        (inputs["x_fp8"], xs_p), (inputs["w_fp8"], ws_p),
        out, inputs["masked_m"], inputs["expected_m"], disable_ue8m0_cast=True)
    return out


def run_aligned_only(inputs):
    """f32 MN-major aligned (NOT packed) + default cast — may skip internal transpose."""
    out = inputs["out"]
    E = inputs["x_fp8"].shape[0]
    xs = torch.stack([get_mn_major_tma_aligned_tensor(inputs["x_scale"][e]) for e in range(E)])
    ws = torch.stack([get_mn_major_tma_aligned_tensor(inputs["w_scale"][e]) for e in range(E)])
    deep_gemm.fp8_m_grouped_gemm_nt_masked(
        (inputs["x_fp8"], xs), (inputs["w_fp8"], ws),
        out, inputs["masked_m"], inputs["expected_m"])
    return out


def check(run_fn, M):
    inputs = C.build(M)
    ref = reference(C.OP, C.PHASE, inputs).clone()
    poison(inputs)
    try:
        cand = run_fn(inputs)
    except Exception as e:
        return False, None, f"EXC: {str(e)[:80]}"
    r = compare(ref, cand, C.OP, C.PHASE, inputs)
    return r["pass"], r.get("calc_diff"), r.get("reason")


def main():
    shapes = [int(x) for x in sys.argv[1:]] or list(C.SHAPES)
    print(f"# packed-ue8m0 EVIDENCE probe (forbidden to ship). shapes={shapes}")
    for M in shapes:
        print(f"\n=== M={M} (baseline target latency <= {C.target_latency_us(M):.2f}us) ===")
        # reference for anchor
        ref_t = C.measure(lambda ins: reference(C.OP, C.PHASE, ins), M, repeat=3)
        print(f"  reference(f32 path):   {ref_t['p50']:.2f}us  MFU={100*ref_t['mfu_p50']:.2f}%")
        for name, fn in [("aligned_only", run_aligned_only), ("packed_ue8m0", run_packed)]:
            ok, cd, reason = check(fn, M)
            if not ok:
                print(f"  {name:<16} INCORRECT: {reason}")
                continue
            t = C.measure(fn, M, repeat=3)
            spd = ref_t["p50"] / t["p50"]
            print(f"  {name:<16} {t['p50']:.2f}us  MFU={100*t['mfu_p50']:.2f}%  "
                  f"calc_diff={cd:.1e}  speedup_vs_ref={spd:.4f}x")


if __name__ == "__main__":
    main()
