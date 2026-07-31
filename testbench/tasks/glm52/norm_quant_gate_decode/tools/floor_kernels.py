"""Floor probes: what does ANY replacement node cost, in-region?

The ceiling lane (delete norm+quant entirely) says 1.23x is the most any fusion
can be worth. These probes say what the cheapest legal occupant of that slot
costs, so the gap between them is the only room a real kernel has:

  nqg_floor_empty    grid (M,), returns immediately          -> launch floor
  nqg_floor_traffic  moves the same bytes, NO row reduction  -> + memory floor
                     (writes a fixed-scale fp8, so it is not correct — it is a
                      cost probe, never a candidate)

Anything that computes an RMS must pay a full-row reduction on top of traffic.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

_FP8_MAX = tl.constexpr(448.0)


@triton.jit
def _nqg_floor_empty_kernel(x_ptr):
    pass


@triton.jit
def _nqg_floor_traffic_kernel(
    hidden_ptr, residual_ptr, weight_ptr, xq_ptr, xs_ptr,
    scale_stride,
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
    w = tl.load(weight_ptr + offs, mask=live, other=0.0).to(tl.float32)
    x = r + h
    tl.store(residual_ptr + base + offs, x.to(tl.bfloat16), mask=live)
    # NO row reduction: a fixed scale stands in for the RMS + per-group amax.
    y = (x * w)
    q = tl.clamp(y, -_FP8_MAX, _FP8_MAX)
    tl.store(xq_ptr + base + offs, q.to(tl.float8e4nv), mask=live)
    wp = tl.arange(0, PPOW2)
    tl.store(xs_ptr + wp * scale_stride + m, wp * 0 + 127, mask=wp < NPACK)


@triton.jit
def _nqg_floor_traffic_split_kernel(
    hidden_ptr, residual_ptr, weight_ptr, xq_ptr, xs_ptr,
    scale_stride,
    K: tl.constexpr, NSPLIT: tl.constexpr, CHUNK: tl.constexpr,
):
    """Same bytes as the traffic probe, but the row is split across NSPLIT CTAs.

    A row reduction cannot be split this way without a second node or a
    cross-CTA handshake, so this is deliberately MORE parallel than any correct
    single-node fused kernel can be — it bounds the traffic term from below.
    """
    pid = tl.program_id(0)
    m = pid // NSPLIT
    c = pid % NSPLIT
    offs = c * CHUNK + tl.arange(0, CHUNK)
    base = m.to(tl.int64) * K
    h = tl.load(hidden_ptr + base + offs).to(tl.float32)
    r = tl.load(residual_ptr + base + offs).to(tl.float32)
    w = tl.load(weight_ptr + offs).to(tl.float32)
    x = r + h
    tl.store(residual_ptr + base + offs, x.to(tl.bfloat16))
    q = tl.clamp(x * w, -_FP8_MAX, _FP8_MAX)
    tl.store(xq_ptr + base + offs, q.to(tl.float8e4nv))
    if c == 0:
        wp = tl.arange(0, 16)
        tl.store(xs_ptr + wp * scale_stride + m, wp * 0 + 127, mask=wp < K // 512)


def make_floor_probes(hidden, residual, weight, K, num_warps=16, nsplit=3):
    M = hidden.shape[0]
    aligned_mn = (M + 3) // 4 * 4
    aligned_k = (K // 128 + 3) // 4 * 4
    xq = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=hidden.device)
    xs = torch.empty((aligned_k // 4, aligned_mn), dtype=torch.int32,
                     device=hidden.device).transpose(0, 1)[:M, :]
    npack = K // 512
    ppow2 = triton.next_power_of_2(npack)

    def empty():
        _nqg_floor_empty_kernel[(M,)](hidden, num_warps=num_warps)
        return xq, xs

    def traffic():
        _nqg_floor_traffic_kernel[(M,)](
            hidden, residual, weight, xq, xs, aligned_mn,
            K=K, NPACK=npack, PPOW2=ppow2, GROUP=128, num_warps=num_warps)
        return xq, xs

    def traffic_split():
        _nqg_floor_traffic_split_kernel[(M * nsplit,)](
            hidden, residual, weight, xq, xs, aligned_mn,
            K=K, NSPLIT=nsplit, CHUNK=K // nsplit, num_warps=num_warps)
        return xq, xs

    return empty, traffic, traffic_split, (xq, xs)
