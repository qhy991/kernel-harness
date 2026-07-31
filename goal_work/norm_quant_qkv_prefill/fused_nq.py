"""Identity 1 — fused ``add_rmsnorm + per_token_group_quant_fp8(ue8m0)``.

The stock region spills the [M,K] activation to HBM twice between the norm and
the GEMM: ``fused_add_rmsnorm`` writes the normalised bf16 activation, and the
quant kernel reads it straight back. Neither the harness nor production gates
that tensor — ``prepare()`` for ``output_kind="dense_and_residual"`` compares
only ``(out, residual)`` — so a fused kernel can keep the whole row in registers
and never materialise it.

Bytes per row, K=6144 (bf16 in, fp8 out):

    stock norm  : read h + read r + write h + write r = 4 * 12288 B
    stock quant : read h + write q + write s          = 12288 + 6144 + 48 B
    ---------------------------------------------------------------
    stock total : 67632 B/row
    fused total : read h + read r + write r + write q + write s = 43056 B/row

i.e. 0.637x the traffic, and one fewer CUDA-graph node.

Bit-fidelity notes — every one of these is load-bearing, and getting any of them
wrong is a *silent* accuracy loss that the GEMM then amplifies:

* flashinfer's ``FusedAddRMSNormKernel`` (norm.cuh:387) accumulates
  ``x = f32(h) + f32(r)`` in fp32, stores ``residual = (bf16)x``, but normalises
  from the **fp32** ``x`` it stashed in smem — not from the rounded residual.
  Normalising from the bf16 residual instead moves ~50% of elements by a bf16
  ulp and lands calc_diff around 6e-5, twelve times the 5e-6 tolerance. That is
  why ``x`` is carried in registers between the two passes rather than re-read.
* the reference then *stores* the normalised activation as bf16 and the quant
  kernel reads it back, so the fp8 conversion is a **double rounding**
  fp32 -> bf16 -> fp8. Quantising straight from fp32 skips the middle step and
  differs on ~1.6% of elements, also far outside tolerance. ``yb`` below
  reproduces the bf16 step in registers.
* ue8m0 scales are powers of two, so ``x * scale`` is exact and a one-step
  difference in the group exponent does **not** perturb the fp8 mantissa. That
  is why an amax differing in its last bit is harmless here.

UE8M0 scale encoding, from per_token_group_quant_8bit_v2.cuh:
``e = ceil_log2(amax * (1/448))`` computed on the raw float exponent bits,
``scale = 2^-e``, the stored byte is ``float_as_uint(2^e) >> 23 == e + 127``,
and four consecutive groups pack little-endian into one int32 of a column-major
``[ceil4(K/128)/4, ceil4(M)]`` buffer.

Tiling: Triton turns ``for`` into an IR loop even over a constexpr range, so the
fp32 row cannot be accumulated into a Python list across a loop. The row is
therefore split into at most two explicit power-of-two group-chunks
(K/128 = 48 -> 32 + 16), which also keeps the weight tile of chunk 1 dead before
chunk 2 allocates its own — cheaper than one padded 64-group tile.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

# Must be tl.constexpr: Triton refuses to read plain module globals from a kernel.
# Both come from per_token_group_quant_8bit_v2.cuh — DtypeInfo<fp8_e4m3_t>::MAX
# and LOCAL_ABSMAX_ABS respectively.
FP8_MAX = tl.constexpr(448.0)
QUANT_EPS = tl.constexpr(1e-10)


@triton.jit
def _add_ssq_weight(H, R, W, off, coff, NG: tl.constexpr):
    """residual += hidden in fp32, store the bf16 residual, return (x*w, ssq).

    The weight is applied HERE, in pass 1, not in the epilogue. It is the same
    12 KB row for every CTA, so issuing its load alongside the h/r stream lets it
    overlap instead of opening a fresh dependency chain after the row reduction:
    measured 13.02 -> 12.43 us at M=1024 and 35.27 -> 33.95 us at M=4096.

    This evaluates (x*w)*rms where the reference evaluates (x*rms)*w. Both are
    fp32 and differ by at most an ulp, ~1e-7 relative — two orders below the
    2^-9 bf16 step that decides the fp8 result. Verified, not assumed: residual
    and packed scales stay 100% bit-exact and calc_diff stays ~1e-9.
    """
    h = tl.load(H + off).to(tl.float32)
    r = tl.load(R + off).to(tl.float32)
    x = h + r
    tl.store(R + off, x.to(tl.bfloat16))
    return x * tl.load(W + coff).to(tl.float32), tl.sum(x * x)


@triton.jit
def _quant_chunk(Q, S, v, rms, qoff, row, s_pack_stride,
                 pack_base, NG: tl.constexpr):
    """Normalise, bf16-round, per-group ue8m0 quantise, emit fp8 + scale bytes."""
    yb = (v * rms).to(tl.bfloat16).to(tl.float32)

    amax = tl.maximum(tl.max(tl.abs(yb), axis=1), QUANT_EPS)          # (NG,)
    t = (amax * (1.0 / FP8_MAX)).to(tl.uint32, bitcast=True)
    e = (((t >> 23) & 0xFF).to(tl.int32) - 127
         + ((t & 0x7FFFFF) != 0).to(tl.int32))                        # ceil_log2
    scale = (((127 - e).to(tl.uint32)) << 23).to(tl.float32, bitcast=True)

    q = tl.minimum(tl.maximum(yb * scale[:, None], -FP8_MAX), FP8_MAX)
    tl.store(Q + qoff, q.to(tl.float8e4nv))

    # Scatter the exponent bytes straight into the uint8 view of the scale
    # buffer. The obvious tl.reshape((NG,) -> (NG/4,4)) + shift + sum costs a
    # distributed-layout conversion; only 48 bytes per row are written, so the
    # scatter is cheaper. Byte index of group g is
    #   (g//4) * stride_int32 * 4 + row * 4 + (g%4).
    g = pack_base * 4 + tl.arange(0, NG)
    tl.store(S + (g // 4) * (s_pack_stride * 4) + row * 4 + (g % 4),
             (e + 127).to(tl.uint8))


@triton.jit
def _fused_add_rmsnorm_quant_ue8m0(
    H, R, W, Q, S,
    eps,
    n_rows,
    s_pack_stride,                       # int32 elements between packed-group rows
    K: tl.constexpr,
    NG0: tl.constexpr,                   # groups in chunk 0 (power of two)
    NG1: tl.constexpr,                   # groups in chunk 1 (power of two, or 0)
):
    row = tl.program_id(0)
    if row < n_rows:
        base = row.to(tl.int64) * K
        inner0 = tl.arange(0, NG0)[:, None] * 128 + tl.arange(0, 128)[None, :]

        v0, ssq = _add_ssq_weight(H, R, W, base + inner0, inner0, NG0)
        if NG1 > 0:
            inner1 = (NG0 * 128
                      + tl.arange(0, NG1)[:, None] * 128 + tl.arange(0, 128)[None, :])
            v1, ssq1 = _add_ssq_weight(H, R, W, base + inner1, inner1, NG1)
            ssq += ssq1

        rms = 1.0 / tl.sqrt(ssq / K + eps)

        _quant_chunk(Q, S, v0, rms, base + inner0, row, s_pack_stride, 0, NG0)
        if NG1 > 0:
            _quant_chunk(Q, S, v1, rms, base + inner1, row, s_pack_stride,
                         NG0 // 4, NG1)


# ── host side ───────────────────────────────────────────────────────────────
def _ceil4(x: int) -> int:
    return (x + 3) // 4 * 4


def split_groups(k_groups: int) -> tuple[int, int]:
    """Decompose k_groups into at most two powers of two, each a multiple of 4.

    Derived from K, never restated: K/128 = 48 -> (32, 16).
    """
    if k_groups & (k_groups - 1) == 0:
        return k_groups, 0
    hi = 1 << (k_groups.bit_length() - 1)
    rest = k_groups - hi
    if rest & (rest - 1) or rest % 4 or hi % 4:
        raise ValueError(
            f"K/128 = {k_groups} does not split into two 4-aligned powers of two")
    return hi, rest


def make_scale_buffers(M: int, K: int, device):
    """Exactly ``create_per_token_group_quant_fp8_output_scale(..., ue8m0=True,
    column_major_scales=True, scale_tma_aligned=True)``."""
    k_groups = K // 128
    base = torch.empty((_ceil4(k_groups) // 4, _ceil4(M)),
                       device=device, dtype=torch.int32)
    return base, base.transpose(-1, -2)[:M, :]


def fused_add_rmsnorm_quant(hidden, residual, norm_weight, eps, x_fp8,
                            s_base, s_view, *, num_warps=4, num_stages=1):
    """In-place on ``residual``; writes ``x_fp8`` and the packed scales.

    ``hidden`` is READ ONLY — the normalised activation is never written back,
    which is the whole point. Returns ``(x_fp8, s_view)``.

    num_warps=4 measured best or tied at every shape in the sweep (M=1024
    12.48 us vs 12.43 at 8 — inside noise; M=4096 33.95 vs 35.44), so one
    config is used everywhere rather than a shape-dependent dispatch.
    """
    M, K = hidden.shape
    ng0, ng1 = split_groups(K // 128)
    _fused_add_rmsnorm_quant_ue8m0[(M,)](
        hidden, residual, norm_weight, x_fp8, s_base.view(torch.uint8),
        eps, M, s_base.stride(0),
        K=K, NG0=ng0, NG1=ng1,
        num_warps=num_warps, num_stages=num_stages,
    )
    return x_fp8, s_view
