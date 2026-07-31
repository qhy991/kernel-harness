"""nqg_v2 — identity 2: the fused node, overlapped with the GEMM via PDL.

Identity 1 (nqg_v1) collapses 3 region nodes to 2 and lands at ~1.05x, well
short of the 1.15x graph gate, because the surviving fused node still costs
~4.1 us in-region against a ~1.8 us budget. Identity 2 attacks the *serialisation*
instead of the node: programmatic dependent launch lets the GEMM's CTAs be
resident and run their prologue (the 12.6 MB weight TMA stream) while the fused
norm+quant is still executing, so the node's cost is hidden rather than removed.

deep_gemm's PDL is OFF by default in this environment (`deep_gemm.get_pdl()` is
False); SGLang production sets SGLANG_DEEPGEMM_PDL=1. The flag is therefore a
legitimate candidate-side choice, but it is NOT part of the fusion, so the gate
run measures `stock` vs `stock+PDL` separately to attribute the two effects.

The global is saved and restored in a `finally` (plan.md §2.6): leaking it would
contaminate the reference timing and invalidate the whole run.
"""
from __future__ import annotations

import deep_gemm
import torch
import triton
import triton.language as tl

NQG_GROUP = 128
_FP8_MAX = tl.constexpr(448.0)
_ABSMAX_FLOOR = tl.constexpr(1e-10)


@triton.jit
def _nqg_pdl_fused_norm_quant_kernel(
    hidden_ptr, residual_ptr, weight_ptr, xq_ptr, xs_ptr,
    eps, scale_stride,
    K: tl.constexpr, NPACK: tl.constexpr, PPOW2: tl.constexpr,
    GROUP: tl.constexpr,
):
    m = tl.program_id(0)
    p = tl.arange(0, PPOW2)[:, None, None]
    j = tl.arange(0, 4)[None, :, None]
    t = tl.arange(0, GROUP)[None, None, :]
    offs = p * (4 * GROUP) + j * GROUP + t
    live = p < NPACK

    base = m.to(tl.int64) * K
    h = tl.load(hidden_ptr + base + offs, mask=live, other=0.0).to(tl.float32)
    r = tl.load(residual_ptr + base + offs, mask=live, other=0.0).to(tl.float32)
    x = r + h
    tl.store(residual_ptr + base + offs, x.to(tl.bfloat16), mask=live)

    ss = tl.sum(x * x)
    rms_rcp = 1.0 / tl.sqrt(ss / K + eps)
    w = tl.load(weight_ptr + offs, mask=live, other=0.0).to(tl.float32)
    y = ((x * rms_rcp) * w).to(tl.bfloat16).to(tl.float32)

    amax = tl.maximum(tl.max(tl.abs(y), axis=2), _ABSMAX_FLOOR)
    bits = (amax * (1.0 / _FP8_MAX)).to(tl.uint32, bitcast=True)
    e = (((bits >> 23) & 0xFF).to(tl.int32) - 127
         + ((bits & 0x7FFFFF) != 0).to(tl.int32))
    y_scale = (((127 - e).to(tl.uint32)) << 23).to(tl.float32, bitcast=True)

    q = tl.clamp(y * y_scale[:, :, None], -_FP8_MAX, _FP8_MAX)
    tl.store(xq_ptr + base + offs, q.to(tl.float8e4nv), mask=live)

    eb = (e + 127) & 0xFF
    word = tl.sum(eb << (tl.arange(0, 4)[None, :] * 8), axis=1)
    wp = tl.arange(0, PPOW2)
    tl.store(xs_ptr + wp * scale_stride + m, word, mask=wp < NPACK)

    # Release the dependent grid only AFTER every store this CTA owns. Triggering
    # earlier would let the GEMM's cudaGridDependencySynchronize() return while
    # x_fp8 is still being written, which is a data race, not an optimisation.
    tl.extra.cuda.gdc_launch_dependents()


def nqg_pdl_fused_norm_quant(hidden, residual, weight, eps, num_warps=16):
    M, K = hidden.shape
    aligned_mn = (M + 3) // 4 * 4
    aligned_k = (K // NQG_GROUP + 3) // 4 * 4
    x_fp8 = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=hidden.device)
    x_scale = torch.empty((aligned_k // 4, aligned_mn), dtype=torch.int32,
                          device=hidden.device).transpose(0, 1)[:M, :]
    npack = K // (4 * NQG_GROUP)
    _nqg_pdl_fused_norm_quant_kernel[(M,)](
        hidden, residual, weight, x_fp8, x_scale, eps, aligned_mn,
        K=K, NPACK=npack, PPOW2=triton.next_power_of_2(npack), GROUP=NQG_GROUP,
        num_warps=num_warps, launch_pdl=True,
    )
    return x_fp8, x_scale


def run(inputs: dict):
    hidden, residual = inputs["hidden"], inputs["residual"]
    saved = deep_gemm.get_pdl()
    try:
        deep_gemm.set_pdl(True)
        x_fp8, x_scale = nqg_pdl_fused_norm_quant(
            hidden, residual, inputs["norm_weight"], inputs["eps"])
        out = inputs["out"]
        deep_gemm.fp8_gemm_nt((x_fp8, x_scale),
                              (inputs["w_fp8"], inputs["w_scale"]), out)
    finally:
        deep_gemm.set_pdl(saved)
    return out, residual
