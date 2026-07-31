"""nqg_v1 — identity 1: fused add-RMSNorm + per-token-group FP8(ue8m0) quant.

Collapses the region's first two nodes into one Triton kernel and drops the
[M,K] bf16 round-trip of the normalized activation entirely: the normalized
value never reaches HBM, it is quantized straight out of registers.

Namespace: every public symbol here is prefixed `nqg_` (norm_quant_gate) so it
cannot collide with the parallel norm_quant_qkv track.

Bit-exactness targets, taken from the stock sources (not guessed):

  sglang/jit_kernel/csrc/gemm/per_token_group_quant_8bit_v2.cuh
    amax      = max(1e-10, max|x| over the 128-group), x read as bf16->f32
    exp       = fast_log2_ceil(amax * (1.0f/448.0f))
                  = ((bits>>23)&0xff) - 127 + (mantissa != 0)
    y_scale   = 2^-exp      (built by bit-shifting the exponent, not exp2f)
    scale byte= float_as_uint(2^exp) >> 23   == exp + 127
    q         = cvt.rn.satfinite.e4m3(clamp(x * y_scale, -448, 448))

  scale layout (create_per_token_group_quant_fp8_output_scale, ue8m0 +
  column_major + tma_aligned): an int32 buffer [ceil4(K/128)/4, ceil4(M)]
  transposed to [M, K/512], so int32 word (g//4, m) packs the exponent bytes of
  groups 4*(g//4)+0..3 in little-endian byte order.
"""
from __future__ import annotations

import deep_gemm
import torch
import triton
import triton.language as tl

NQG_GROUP = 128
NQG_FP8_MAX = 448.0
NQG_ABSMAX_FLOOR = 1e-10

# Triton can only read module globals that are constexpr-wrapped.
_FP8_MAX = tl.constexpr(448.0)
_ABSMAX_FLOOR = tl.constexpr(1e-10)


@triton.jit
def _nqg_fused_norm_quant_kernel(
    hidden_ptr, residual_ptr, weight_ptr, xq_ptr, xs_ptr,
    eps,
    scale_stride,                    # int32 stride between packed k-groups == ceil4(M)
    K: tl.constexpr,
    NPACK: tl.constexpr,             # K // 512  (4 groups of 128 per int32 word)
    PPOW2: tl.constexpr,             # next_pow2(NPACK) — tl.arange needs a power of 2
    GROUP: tl.constexpr,             # 128
):
    m = tl.program_id(0)

    # K = 6144 = 48*128 factors as 12 packed words x 4 groups x 128, and 12 is
    # not a power of 2, so the pack axis is padded to PPOW2 and masked.
    p = tl.arange(0, PPOW2)[:, None, None]        # packed-word index
    j = tl.arange(0, 4)[None, :, None]            # group within word
    t = tl.arange(0, GROUP)[None, None, :]        # element within group
    offs = p * (4 * GROUP) + j * GROUP + t        # [PPOW2, 4, GROUP]
    live = p < NPACK

    base = m.to(tl.int64) * K
    h = tl.load(hidden_ptr + base + offs, mask=live, other=0.0).to(tl.float32)
    r = tl.load(residual_ptr + base + offs, mask=live, other=0.0).to(tl.float32)

    # residual += hidden, rounded to bf16 and stored — the next decoder layer
    # reads exactly these bytes, and the harness gates them.
    x = r + h
    tl.store(residual_ptr + base + offs, x.to(tl.bfloat16), mask=live)

    # RMSNorm over the UNROUNDED fp32 sum. Measured, not assumed: normalizing the
    # bf16-rounded residual instead moves 19561/98304 output elements, while the
    # unrounded sum reproduces the stock kernel to within 2/98304 (that residue is
    # the fp32 reduction order, which is not reproducible outside its own kernel).
    # See tools/probe_rmsnorm_formula.py.
    # Padded lanes carry 0 and so contribute nothing to the sum of squares.
    ss = tl.sum(x * x)
    rms_rcp = 1.0 / tl.sqrt(ss / K + eps)
    w = tl.load(weight_ptr + offs, mask=live, other=0.0).to(tl.float32)
    # bf16 round-trip kept on purpose: the stock quant kernel consumes bf16.
    y = ((x * rms_rcp) * w).to(tl.bfloat16).to(tl.float32)

    # ── per-128-group ue8m0 quant ──
    amax = tl.maximum(tl.max(tl.abs(y), axis=2), _ABSMAX_FLOOR)   # [PPOW2,4]
    bits = (amax * (1.0 / _FP8_MAX)).to(tl.uint32, bitcast=True)
    e = (((bits >> 23) & 0xFF).to(tl.int32) - 127
         + ((bits & 0x7FFFFF) != 0).to(tl.int32))
    y_scale = (((127 - e).to(tl.uint32)) << 23).to(tl.float32, bitcast=True)

    q = tl.clamp(y * y_scale[:, :, None], -_FP8_MAX, _FP8_MAX)
    tl.store(xq_ptr + base + offs, q.to(tl.float8e4nv), mask=live)

    # exponent byte per group, packed little-endian into one int32 per 4 groups.
    # The byte fields are disjoint, so the int32 sum IS the bitwise OR.
    eb = (e + 127) & 0xFF                                            # [PPOW2,4]
    word = tl.sum(eb << (tl.arange(0, 4)[None, :] * 8), axis=1)      # [PPOW2]
    wp = tl.arange(0, PPOW2)
    tl.store(xs_ptr + wp * scale_stride + m, word, mask=wp < NPACK)


def nqg_fused_norm_quant(hidden, residual, weight, eps, num_warps=16):
    """In-place residual update + fused quant. Returns (x_fp8, x_scale)."""
    M, K = hidden.shape
    aligned_mn = (M + 3) // 4 * 4
    aligned_k = (K // NQG_GROUP + 3) // 4 * 4
    x_fp8 = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=hidden.device)
    x_scale = torch.empty((aligned_k // 4, aligned_mn), dtype=torch.int32,
                          device=hidden.device).transpose(0, 1)[:M, :]
    npack = K // (4 * NQG_GROUP)
    _nqg_fused_norm_quant_kernel[(M,)](
        hidden, residual, weight, x_fp8, x_scale,
        eps, aligned_mn,
        K=K, NPACK=npack, PPOW2=triton.next_power_of_2(npack), GROUP=NQG_GROUP,
        num_warps=num_warps,
    )
    return x_fp8, x_scale


def run(inputs: dict):
    hidden, residual = inputs["hidden"], inputs["residual"]
    x_fp8, x_scale = nqg_fused_norm_quant(
        hidden, residual, inputs["norm_weight"], inputs["eps"])
    out = inputs["out"]
    deep_gemm.fp8_gemm_nt((x_fp8, x_scale), (inputs["w_fp8"], inputs["w_scale"]), out)
    return out, residual
