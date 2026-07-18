"""Escalation probe: contiguous grouped GEMM with timed gather/scatter.

Tests Codex's one flagged non-bespoke lead — whether DeepGEMM's contiguous
grouped-GEMM entry point (m_grouped_fp8_gemm_nt_contiguous) can cut the masked
call's fixed preprocessing tax for M=4096, with ALL gather/pack/scatter cost
inside the timed window and the frozen f32-block-scale numerics preserved
(disable_ue8m0_cast=False, no re-quantization). Correctness-gated.

Layout: pack each expert's valid masked_m[e] rows into a 128-aligned contiguous
buffer, build m_indices, run the contiguous GEMM, scatter valid rows back into
the (E, expected_m, N) out buffer. Padding rows carry m_indices = -1 (skipped).
"""
from __future__ import annotations

import sys

import torch
import deep_gemm

import common as C
from glm52_ops import compare, poison, reference

ALIGN = deep_gemm.get_mk_alignment_for_contiguous_layout()  # 128


def run_contiguous(inputs):
    """Stateless: gather -> contiguous grouped GEMM -> scatter, all timed."""
    x_fp8, x_scale = inputs["x_fp8"], inputs["x_scale"]
    w_fp8, w_scale = inputs["w_fp8"], inputs["w_scale"]
    masked_m = inputs["masked_m"]
    out = inputs["out"]
    E, _, K = x_fp8.shape
    N = out.shape[-1]
    dev = x_fp8.device

    mm = masked_m.tolist()
    padded = [((m + ALIGN - 1) // ALIGN) * ALIGN for m in mm]
    offs, tot = [], 0
    for p in padded:
        offs.append(tot); tot += p

    a = torch.empty(tot, K, dtype=x_fp8.dtype, device=dev)
    a_sf = torch.zeros(tot, K // 128, dtype=x_scale.dtype, device=dev)
    m_idx = torch.full((tot,), -1, dtype=torch.int32, device=dev)
    for e in range(E):
        o, m = offs[e], mm[e]
        if m:
            a[o:o + m] = x_fp8[e, :m]
            a_sf[o:o + m] = x_scale[e, :m]
            m_idx[o:o + m] = e
    d = torch.empty(tot, N, dtype=torch.bfloat16, device=dev)
    deep_gemm.m_grouped_fp8_gemm_nt_contiguous((a, a_sf), (w_fp8, w_scale), d, m_idx)
    for e in range(E):
        o, m = offs[e], mm[e]
        if m:
            out[e, :m] = d[o:o + m]
    return out


def check(run_fn, M):
    inputs = C.build(M)
    ref = reference(C.OP, C.PHASE, inputs).clone()
    poison(inputs)
    try:
        cand = run_fn(inputs)
    except Exception as e:
        return False, None, f"EXC: {str(e)[:120]}"
    r = compare(ref, cand, C.OP, C.PHASE, inputs)
    return r["pass"], r.get("calc_diff"), r.get("reason")


def main():
    shapes = [int(x) for x in sys.argv[1:]] or list(C.SHAPES)
    print(f"# contiguous grouped-GEMM escalation probe (ALIGN={ALIGN}). shapes={shapes}")
    for M in shapes:
        ref_t = C.measure(lambda ins: reference(C.OP, C.PHASE, ins), M, repeat=3)
        ok, cd, reason = check(run_contiguous, M)
        line = (f"M={M}: ref {ref_t['p50']:.2f}us/{100*ref_t['mfu_p50']:.2f}% | ")
        if not ok:
            print(line + f"contiguous INCORRECT: {reason}")
            continue
        t = C.measure(run_contiguous, M, repeat=3)
        spd = ref_t["p50"] / t["p50"]
        meets = "MEETS" if t["mfu_p50"] >= C.target_mfu(M) else "miss"
        print(line + f"contiguous {t['p50']:.2f}us/{100*t['mfu_p50']:.2f}% "
              f"calc_diff={cd:.1e} speedup={spd:.4f}x target={100*C.target_mfu(M):.0f}% [{meets}]")


if __name__ == "__main__":
    main()
