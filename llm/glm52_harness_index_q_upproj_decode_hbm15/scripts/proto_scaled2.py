"""Prototype 2: split-K occupancy + tl.dot_scaled fused MMA.

Combines the two Round-0 wins: many CTAs (split-K, grid (N/BN, SPLIT_K)) for HBM
occupancy, and a fused/pipelined block-scaled MMA (dot_scaled, native MXFP8) that
avoids the acc += dot*(sx*sw) dependency. Each CTA does one dot_scaled over its
GROUPS_PER_SPLIT*128 K-slab; last CTA per N-tile reduces FP32 partials (L2-resident).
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
def _sk_scaled(x_ptr, wt_ptr, xs_ptr, ws_ptr, part_ptr, lock_ptr, o_ptr, M, N, K,
               sxm, sxk, swk, swn, sxsm, sxsk, wsn, wsk, ps, pm, pn, om, on,
               BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
               GS: tl.constexpr, SPLIT_K: tl.constexpr):
    n_tile = tl.program_id(0)
    sid = tl.program_id(1)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = n_tile * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    offs_sk = tl.arange(0, BLOCK_K // GS)
    k0 = sid * BLOCK_K
    x = tl.load(x_ptr + offs_m[:, None] * sxm + (k0 + offs_k)[None, :] * sxk)
    wt = tl.load(wt_ptr + (k0 + offs_k)[:, None] * swk + offs_n[None, :] * swn)
    xs = tl.load(xs_ptr + offs_m[:, None] * sxsm + (k0 // GS + offs_sk)[None, :] * sxsk)
    ws = tl.load(ws_ptr + offs_n[:, None] * wsn + (k0 // GS + offs_sk)[None, :] * wsk)
    acc = tl.dot_scaled(x, xs, "e4m3", wt, ws, "e4m3")
    if SPLIT_K == 1:
        tl.store(o_ptr + offs_m[:, None] * om + offs_n[None, :] * on, acc.to(tl.bfloat16))
        return
    tl.store(part_ptr + sid * ps + offs_m[:, None] * pm + offs_n[None, :] * pn, acc)
    arrived = tl.atomic_add(lock_ptr + n_tile, 1, sem="acq_rel", scope="gpu")
    if arrived == SPLIT_K - 1:
        red = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for s in tl.static_range(SPLIT_K):
            red += tl.load(part_ptr + s * ps + offs_m[:, None] * pm + offs_n[None, :] * pn)
        tl.store(o_ptr + offs_m[:, None] * om + offs_n[None, :] * on, red.to(tl.bfloat16))
        tl.store(lock_ptr + n_tile, 0)


_LOCK = {}
def lock(dev, n):
    k = (dev.index or 0, n)
    if k not in _LOCK: _LOCK[k] = torch.zeros(n, dtype=torch.int32, device=dev)
    return _LOCK[k]


def e8(sf): return ((sf.view(torch.int32) >> 23) & 0xFF).to(torch.uint8)

def build(inp):
    x = inp["x_fp8"]; w = inp["w_fp8"]; M, K = x.shape; N = w.shape[0]
    xs = e8(inp["x_scale"].contiguous()).repeat_interleave(4, 1).contiguous()
    ws = e8(inp["w_scale"].contiguous()).repeat_interleave(4, 1).repeat_interleave(128, 0).contiguous()
    return x, w.t(), xs, ws, M, N, K


def run(x, wt, xs, ws, M, N, K, BN, SK, warps, stages):
    dev = x.device
    BLOCK_K = K // SK
    ntiles = N // BN
    BM = max(16, triton.next_power_of_2(M))
    out = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
    if SK == 1:
        part = out; lk = out; ps = pm = pn = 0
    else:
        part = torch.empty((SK, M, N), dtype=torch.float32, device=dev)
        lk = lock(dev, ntiles); ps, pm, pn = part.stride()
    _sk_scaled[(ntiles, SK)](
        x, wt, xs, ws, part, lk, out, M, N, K,
        x.stride(0), x.stride(1), wt.stride(0), wt.stride(1),
        xs.stride(0), xs.stride(1), ws.stride(0), ws.stride(1),
        ps, pm, pn, out.stride(0), out.stride(1),
        BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BLOCK_K, GS=32, SPLIT_K=SK,
        num_warps=warps, num_stages=stages)
    return out


def cd(a, b):
    a = a.double(); b = b.double()
    return (((a - b) ** 2).sum() / ((a ** 2).sum() + (b ** 2).sum())).item()


def main():
    dev = torch.device("cuda:0")
    CEIL = {16: 7.1296, 32: 7.266986667}
    cfgs = [(128,2,8,4),(128,4,8,3),(64,4,4,4),(64,8,4,3),(128,8,8,3),
            (64,2,4,4),(256,2,8,4),(128,4,4,4),(32,4,4,4),(64,4,8,3)]
    for M in (16, 32):
        inp = ops.build_inputs("index_q_upproj", "decode", M, device=dev, seed=0)
        ref = ops.reference("index_q_upproj", "decode",
                            {k: (v.clone() if torch.is_tensor(v) else v) for k, v in inp.items()}).clone()
        x, wt, xs, ws, M_, N, K = build(inp)
        print(f"\n== M={M} ==")
        for BN, SK, warps, stages in cfgs:
            if (K // SK) % 32: continue
            try:
                out = run(x, wt, xs, ws, M_, N, K, BN, SK, warps, stages)
                torch.cuda.synchronize(); d = cd(out, ref)
                s = [tmg.time_runnable(lambda: run(x, wt, xs, ws, M_, N, K, BN, SK, warps, stages),
                                       warmup=3, rep=30, device=dev) for _ in range(6)]
                us = statistics.median(s) * 1e3
                byts = ops.cost("index_q_upproj", "decode", M)[1]
                hbm = byts / (us * 1e-6) / 8e12
                tag = "  <<<15%" if (us < CEIL[M] and d < 5e-6) else (" DIFF!" if d >= 5e-6 else "")
                print(f"  BN={BN:4d} SK={SK} w{warps} s{stages}: {us:7.3f}us {hbm*100:6.2f}%  diff={d:.1e}{tag}")
            except Exception as e:
                print(f"  BN={BN} SK={SK} w{warps} s{stages}: ERR {str(e)[:60]}")


if __name__ == "__main__":
    main()
