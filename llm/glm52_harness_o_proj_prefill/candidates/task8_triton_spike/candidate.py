"""Custom fused blockwise-scaled FP8 GEMM (Triton, autotuned) — task8 spike.

Fuses ue8m0 scale handling into the GEMM (no separate scale-transform kernels).
Stateless: scales are ue8m0-rounded per call to match the reference and never
cached; inputs are never mutated. Tests whether a fused custom kernel can
approach the M=2048 target vs DeepGEMM's tcgen05 kernel.
"""
from __future__ import annotations
import torch, triton, triton.language as tl
import deep_gemm

_CFGS = [
    triton.Config({'BM': bm, 'BN': bn, 'BK': 128}, num_warps=nw, num_stages=ns)
    for bm in (64, 128) for bn in (128, 256) for nw in (4, 8) for ns in (3, 4)
]


@triton.autotune(configs=_CFGS, key=['M', 'N', 'K'])
@triton.jit
def _fp8_bw_gemm(
    x_ptr, w_ptr, xs_ptr, ws_ptr, out_ptr, M, N, K,
    sx_m, sx_k, sw_n, sw_k, so_m, so_n, sxs_m, sxs_k, sws_n, sws_k,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0); pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    WB: tl.constexpr = BN // 128           # weight-scale N-blocks spanned by this tile
    for kb in range(0, K // BK):
        koff = kb * BK
        x = tl.load(x_ptr + rm[:, None] * sx_m + (koff + rk)[None, :] * sx_k,
                    mask=rm[:, None] < M, other=0.0)
        w = tl.load(w_ptr + rn[:, None] * sw_n + (koff + rk)[None, :] * sw_k,
                    mask=rn[:, None] < N, other=0.0)
        p = tl.dot(x, tl.trans(w), out_dtype=tl.float32)
        xs = tl.load(xs_ptr + rm * sxs_m + kb * sxs_k, mask=rm < M, other=0.0)
        wnb = (rn // 128)
        ws = tl.load(ws_ptr + wnb * sws_n + kb * sws_k, mask=rn < N, other=0.0)  # (BN,)
        acc += p * xs[:, None] * ws[None, :]
    tl.store(out_ptr + rm[:, None] * so_m + rn[None, :] * so_n, acc.to(tl.bfloat16),
             mask=(rm[:, None] < M) & (rn[None, :] < N))


def run(inputs: dict):
    x = inputs["x_fp8"]; w = inputs["w_fp8"]
    xs = deep_gemm.ceil_to_ue8m0(inputs["x_scale"])
    ws = deep_gemm.ceil_to_ue8m0(inputs["w_scale"])
    out = inputs["out"]
    M, K = x.shape; N = w.shape[0]
    grid = lambda meta: (triton.cdiv(M, meta['BM']), triton.cdiv(N, meta['BN']))
    _fp8_bw_gemm[grid](
        x, w, xs, ws, out, M, N, K,
        x.stride(0), x.stride(1), w.stride(0), w.stride(1), out.stride(0), out.stride(1),
        xs.stride(0), xs.stride(1), ws.stride(0), ws.stride(1),
    )
    return out
