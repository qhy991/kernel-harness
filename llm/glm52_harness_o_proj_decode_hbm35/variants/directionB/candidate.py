"""Direction B — byte-efficient single-pass Triton FP8 block-scaled GEMM for GLM-5.2
o_proj decode. Unlike the seed's split-K path (which writes float32 partials and re-reads
them in a second reduction kernel — extra HBM traffic and a second launch), this accumulates
the whole K reduction in registers and writes bf16 `out` directly in ONE kernel. Applied to
both frozen shapes. Stateless; consumes the frozen inputs as given.

This is a comparison attempt against the packed-DeepGEMM winner; it is not the final
selected candidate.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_N": bn}, num_warps=nw, num_stages=ns)
        for bn in (32, 64, 128, 256)
        for nw in (4, 8)
        for ns in (2, 3, 4)
    ],
    key=["M", "N", "K"],
)
@triton.jit
def _fp8_block_scaled_gemm_direct(
    x_ptr, w_ptr, xs_ptr, ws_ptr, out_ptr,
    M, N, K,
    stride_xm, stride_xk, stride_wn, stride_wk,
    stride_xsm, stride_xsk, stride_wsn, stride_wsk,
    stride_om, stride_on,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, K_BLOCKS: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, 128)
    m_mask = offs_m < M
    n_mask = offs_n < N

    x_base = x_ptr + offs_m[:, None] * stride_xm
    w_base = w_ptr + offs_n[None, :] * stride_wn
    scale_n = offs_n // 128  # w_scale is per-128 N-block; one gather per output column

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for kb in range(0, K_BLOCKS):
        kk = kb * 128 + offs_k
        x = tl.load(x_base + kk[None, :] * stride_xk, mask=m_mask[:, None], other=0.0)
        w = tl.load(w_base + kk[:, None] * stride_wk, mask=n_mask[None, :], other=0.0)
        sx = tl.load(xs_ptr + offs_m * stride_xsm + kb * stride_xsk, mask=m_mask, other=0.0)
        sw = tl.load(ws_ptr + scale_n * stride_wsn + kb * stride_wsk, mask=n_mask, other=0.0)
        acc += tl.dot(x, w, out_dtype=tl.float32) * sx[:, None] * sw[None, :]

    out = out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    tl.store(out, acc.to(tl.bfloat16), mask=m_mask[:, None] & n_mask[None, :])


@torch.no_grad()
def run(inputs: dict):
    x = inputs["x_fp8"]
    w = inputs["w_fp8"]
    xs = inputs["x_scale"]
    ws = inputs["w_scale"]
    out = inputs["out"]
    M, K = x.shape
    N = w.shape[0]
    block_m = max(16, triton.next_power_of_2(M))
    grid = lambda meta: (triton.cdiv(M, block_m), triton.cdiv(N, meta["BLOCK_N"]))
    _fp8_block_scaled_gemm_direct[grid](
        x, w, xs, ws, out,
        M, N, K,
        x.stride(0), x.stride(1), w.stride(0), w.stride(1),
        xs.stride(0), xs.stride(1), ws.stride(0), ws.stride(1),
        out.stride(0), out.stride(1),
        BLOCK_M=block_m, K_BLOCKS=K // 128,
    )
    return out
