"""GLM-5.2 Indexer Q Up-Projection (decode) — fused split-K FP8 GEMM.

out[M,4096] = x_fp8[M,2048] @ w_fp8[4096,2048].T with per-token float32 block
scales (x_scale[M, K/128]) and per-block weight scales (w_scale[N/128, K/128]).

The stock deep_gemm path saturates only ~4% of B200 HBM at M in {16,32}: a skinny
GEMM whose only real work is streaming the 8.4 MB weight once, but whose kernel
launches too few CTAs to keep the memory system busy. This kernel spreads the K
reduction across SPLIT_K CTAs per N-tile, so the weight is streamed by
N_TILES*SPLIT_K CTAs concurrently. Each CTA accumulates its K-groups into an FP32
partial; when SPLIT_K>1 the last sibling to arrive at a per-N-tile semaphore
reduces the FP32 partials and writes bf16 output in the *same* launch — one
kernel, one reduction, no per-call memset (the semaphore is reused and re-armed
in place by that final CTA).

Config is overridable via env for tuning sweeps; the defaults below are the
committed configuration.
"""
from __future__ import annotations

import os

import torch
import triton
import triton.language as tl


def _env_int(name: str, default: int) -> int:
    v = os.environ.get(name)
    return int(v) if v is not None and v != "" else default


# ── committed configuration (env-overridable for sweeps) ──
# Tuned on B200 GPU0. Best correct config per shape (both use SPLIT_K=8, warps=4):
#   M<=16 -> BLOCK_N=32 (7.7us / ~13.8%),  M=32 -> BLOCK_N=64 (9.7us / ~11.2%).
_BLOCK_N = _env_int("IQU_BLOCK_N", 0)       # 0 => auto per shape; else must divide 128
_SPLIT_K = _env_int("IQU_SPLIT_K", 8)       # K-groups split factor; must divide K/128
_NUM_WARPS = _env_int("IQU_NUM_WARPS", 0)   # 0 => auto (4)
_NUM_STAGES = _env_int("IQU_NUM_STAGES", 3)
_GROUP = 128                                 # K quant-group / scale-block size


def _block_n(M: int) -> int:
    if _BLOCK_N:
        return _BLOCK_N
    return 32 if M <= 16 else 64


def _num_warps(M: int) -> int:
    return _NUM_WARPS if _NUM_WARPS else 4


@triton.jit
def _fused_splitk_gemm(
    x_ptr, w_ptr, sx_ptr, sw_ptr, partial_ptr, lock_ptr, out_ptr,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_sxm, stride_sxj,
    stride_swn, stride_swj,
    stride_ps, stride_pm, stride_pn,
    stride_om, stride_on,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    GROUPS_PER_SPLIT: tl.constexpr, SPLIT_K: tl.constexpr,
):
    n_tile = tl.program_id(0)
    sid = tl.program_id(1)

    offs_m = tl.arange(0, BLOCK_M)
    offs_n = n_tile * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m < M
    # N-block index into w_scale (BLOCK_N divides 128, so a tile lies in one block).
    n_blk = (n_tile * BLOCK_N) // 128

    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    w_ptrs = w_ptr + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    g0 = sid * GROUPS_PER_SPLIT
    for gg in tl.static_range(GROUPS_PER_SPLIT):
        kb = g0 + gg
        k0 = kb * BLOCK_K
        x = tl.load(x_ptrs + k0 * stride_xk, mask=m_mask[:, None], other=0.0)
        w = tl.load(w_ptrs + k0 * stride_wk)
        dot = tl.dot(x, w, out_dtype=tl.float32)
        sx = tl.load(sx_ptr + offs_m * stride_sxm + kb * stride_sxj,
                     mask=m_mask, other=0.0)
        sw = tl.load(sw_ptr + n_blk * stride_swn + kb * stride_swj)
        acc += dot * (sx[:, None] * sw)

    if SPLIT_K == 1:
        # No reduction needed: this CTA owns the whole K range for its N-tile.
        o_ptrs = out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
        tl.store(o_ptrs, acc.to(tl.bfloat16), mask=m_mask[:, None])
        return

    p_ptrs = (partial_ptr + sid * stride_ps
              + offs_m[:, None] * stride_pm + offs_n[None, :] * stride_pn)
    tl.store(p_ptrs, acc, mask=m_mask[:, None])

    # Release publishes this CTA's partial; the final arrival for this N-tile
    # acquires all sibling stores, reduces them in fixed order, writes bf16, and
    # re-arms this tile's semaphore in place (no separate memset kernel).
    arrived = tl.atomic_add(lock_ptr + n_tile, 1, sem="acq_rel", scope="gpu")
    if arrived == SPLIT_K - 1:
        out_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for s in tl.static_range(SPLIT_K):
            p = tl.load(
                partial_ptr + s * stride_ps
                + offs_m[:, None] * stride_pm + offs_n[None, :] * stride_pn,
                mask=m_mask[:, None], other=0.0)
            out_acc += p
        o_ptrs = out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
        tl.store(o_ptrs, out_acc.to(tl.bfloat16), mask=m_mask[:, None])
        tl.store(lock_ptr + n_tile, 0)


# Reused per-(device, stream) semaphore — one int32 counter per N-tile. Persisting
# it across calls and re-arming in-kernel avoids a per-call memset launch, which
# would otherwise widen the measured device span.
_SEMAPHORES: dict[tuple[int, int, int], torch.Tensor] = {}


def _semaphore(device: torch.device, n_tiles: int) -> torch.Tensor:
    key = (device.index or 0, torch.cuda.current_stream(device).stream_id, n_tiles)
    lock = _SEMAPHORES.get(key)
    if lock is None:
        lock = torch.zeros(n_tiles, dtype=torch.int32, device=device)
        _SEMAPHORES[key] = lock
    return lock


@torch.no_grad()
def run(inputs: dict):
    x = inputs["x_fp8"]
    sx = inputs["x_scale"]
    w = inputs["w_fp8"]
    sw = inputs["w_scale"]
    M, K = x.shape
    N = w.shape[0]

    groups = K // _GROUP
    split_k = _SPLIT_K
    if groups % split_k:
        raise ValueError(f"K/128={groups} not divisible by SPLIT_K={split_k}")
    block_n = _block_n(M)
    if N % block_n or _GROUP % block_n:
        raise ValueError(f"bad BLOCK_N={block_n} for N={N}")
    n_tiles = N // block_n
    block_m = max(16, triton.next_power_of_2(M))

    out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    if split_k == 1:
        partial = out  # unused by the kernel on this path
        lock = out
        ps0 = ps1 = ps2 = 0
    else:
        partial = torch.empty((split_k, M, N), dtype=torch.float32, device=x.device)
        lock = _semaphore(x.device, n_tiles)
        ps0, ps1, ps2 = partial.stride(0), partial.stride(1), partial.stride(2)

    _fused_splitk_gemm[(n_tiles, split_k)](
        x, w, sx, sw, partial, lock, out,
        M, N, K,
        x.stride(0), x.stride(1),
        w.stride(0), w.stride(1),
        sx.stride(0), sx.stride(1),
        sw.stride(0), sw.stride(1),
        ps0, ps1, ps2,
        out.stride(0), out.stride(1),
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=_GROUP,
        GROUPS_PER_SPLIT=groups // split_k, SPLIT_K=split_k,
        num_warps=_num_warps(M), num_stages=_NUM_STAGES,
    )
    return out
