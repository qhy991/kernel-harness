"""Prototype: block-scaled FP8 GEMM via tl.dot_scaled (native MXFP8 path).

Our scales are per-128-K powers-of-two (UE8M0) stored as f32. dot_scaled wants
E8M0 uint8 scales at group_size=32, shape [M,K//32] / [N,K//32]. A power-of-two
f32 2^e has exponent field e+127 = exactly the E8M0 byte, and each 128-group maps
to 4 identical E8M0 bytes. So we byte-extract + repeat_interleave(4). The fused
`acc` gives a pipelined K-loop (unlike acc += dot*(sx*sw)).
"""
from __future__ import annotations
import importlib.util, sys, statistics
from pathlib import Path
import torch, triton
import triton.language as tl

H = Path("/home/qinhaiyan/Kernel-Harness/testbench/harness")
def load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s)
    sys.modules[n] = m; s.loader.exec_module(m); return m
ops = load("_o", H / "glm52_ops.py"); tmg = load("_t", H / "timing.py")


@triton.jit
def _scaled_gemm(x_ptr, wt_ptr, xs_ptr, ws_ptr, o_ptr, M, N, K,
                 sxm, sxk, swk, swn, sxs_m, sxs_k, sws_n, sws_k, som, son,
                 BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                 GS: tl.constexpr):
    pid_n = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    offs_sk = tl.arange(0, BLOCK_K // GS)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in tl.range(0, K, BLOCK_K):
        x = tl.load(x_ptr + offs_m[:, None] * sxm + (k0 + offs_k)[None, :] * sxk)
        wt = tl.load(wt_ptr + (k0 + offs_k)[:, None] * swk + offs_n[None, :] * swn)
        xs = tl.load(xs_ptr + offs_m[:, None] * sxs_m + (k0 // GS + offs_sk)[None, :] * sxs_k)
        ws = tl.load(ws_ptr + offs_n[:, None] * sws_n + (k0 // GS + offs_sk)[None, :] * sws_k)
        acc = tl.dot_scaled(x, xs, "e4m3", wt, ws, "e4m3", acc=acc)
    tl.store(o_ptr + offs_m[:, None] * som + offs_n[None, :] * son,
             acc.to(tl.bfloat16))


def e8m0_bytes(sf_f32: torch.Tensor) -> torch.Tensor:
    # power-of-two f32 -> exponent field byte (E8M0). shape kept, dtype uint8.
    return ((sf_f32.view(torch.int32) >> 23) & 0xFF).to(torch.uint8)


def build_scaled(inp, dev):
    x = inp["x_fp8"]; w = inp["w_fp8"]; M, K = x.shape; N = w.shape[0]
    sx = inp["x_scale"].contiguous(); sw = inp["w_scale"].contiguous()   # [M,16], [N/128,16]
    # expand per-128 -> per-32 (repeat 4), then per-row for w (N/128 -> N)
    xs = e8m0_bytes(sx).repeat_interleave(4, dim=1).contiguous()         # [M, 64]
    ws_blk = e8m0_bytes(sw).repeat_interleave(4, dim=1)                  # [N/128, 64]
    ws = ws_blk.repeat_interleave(128, dim=0).contiguous()              # [N, 64]
    return x, w, xs, ws, M, N, K


def run_scaled(x, w, xs, ws, M, N, K, BLOCK_N, BLOCK_K, warps, stages):
    dev = x.device
    wt = w.t()  # [K,N] view (strides (1,K))
    out = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
    BLOCK_M = max(16, triton.next_power_of_2(M))
    _scaled_gemm[(N // BLOCK_N,)](
        x, wt, xs, ws, out, M, N, K,
        x.stride(0), x.stride(1), wt.stride(0), wt.stride(1),
        xs.stride(0), xs.stride(1), ws.stride(0), ws.stride(1),
        out.stride(0), out.stride(1),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, GS=32,
        num_warps=warps, num_stages=stages)
    return out


def cd(a, b):
    a = a.double(); b = b.double()
    return (((a - b) ** 2).sum() / ((a ** 2).sum() + (b ** 2).sum())).item()


def main():
    dev = torch.device("cuda:0")
    CEIL = {16: 7.1296, 32: 7.266986667}
    for M in (16, 32):
        inp = ops.build_inputs("index_q_upproj", "decode", M, device=dev, seed=0)
        ref = ops.reference("index_q_upproj", "decode",
                            {k: (v.clone() if torch.is_tensor(v) else v) for k, v in inp.items()}).clone()
        x, w, xs, ws, M_, N, K = build_scaled(inp, dev)
        print(f"\n== M={M}  x{tuple(x.shape)} xs{tuple(xs.shape)} ws{tuple(ws.shape)} ==")
        for BLOCK_N, BLOCK_K, warps, stages in [(128,128,8,3),(64,128,4,4),(128,256,8,4),
                                                (64,256,4,4),(256,128,8,4),(128,128,4,4),
                                                (64,512,4,4),(128,512,8,4)]:
            try:
                out = run_scaled(x, w, xs, ws, M_, N, K, BLOCK_N, BLOCK_K, warps, stages)
                torch.cuda.synchronize()
                d = cd(out, ref)
                s = [tmg.time_runnable(lambda: run_scaled(x, w, xs, ws, M_, N, K, BLOCK_N, BLOCK_K, warps, stages),
                                       warmup=3, rep=30, device=dev) for _ in range(6)]
                us = statistics.median(s) * 1e3
                byts = ops.cost("index_q_upproj", "decode", M)[1]
                hbm = byts / (us * 1e-9) / 8e12 * 1e3
                tag = "  <<<15%" if (us < CEIL[M] and d < 5e-6) else ("  (diff!)" if d >= 5e-6 else "")
                print(f"  BN={BLOCK_N:4d} BK={BLOCK_K:4d} w{warps} s{stages}: {us:7.3f}us {hbm*100:6.2f}%  diff={d:.1e}{tag}")
            except Exception as e:
                print(f"  BN={BLOCK_N} BK={BLOCK_K} w{warps} s{stages}: ERR {type(e).__name__}: {str(e)[:70]}")


if __name__ == "__main__":
    main()
