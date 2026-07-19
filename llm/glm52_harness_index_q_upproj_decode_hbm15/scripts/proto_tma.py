"""Prototype 3: TMA-loaded split-K FP8 GEMM (source mechanism for the W read).

NCU on the acc-based split-K candidate showed it is *latency* bound, not
bandwidth bound: DRAM at ~10%, W read exactly once, warps stalling on
long_scoreboard (global-load latency) at 20-40% occupancy. TMA (Tensor Memory
Accelerator) issues bulk async W-tile loads via the copy engine + mbarrier, so a
small number of warps can keep many W loads in flight and drive a deep software
pipeline — exactly the missing memory-level parallelism.

Layout: N-major transposed output. W[N,K] is row-major (K contiguous), so a TMA
tile [BLOCK_N, BLOCK_K] keeps K as the contiguous inner dim (TMA requirement).
We compute acc[BN,BM] = dot(w_tile[BN,BK], xT[BK,BM]) = out[m,n], scale in the
K-loop, and store transposed. x is tiny (M<=32) so it uses a plain load + trans.
"""
from __future__ import annotations
import importlib.util, sys, statistics
from pathlib import Path
import torch, triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

H = Path("/home/qinhaiyan/Kernel-Harness/testbench/harness")
def load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s)
    sys.modules[n] = m; s.loader.exec_module(m); return m
ops = load("_o", H / "glm52_ops.py"); tmg = load("_t", H / "timing.py")


@triton.jit
def _tma_sk(w_desc, x_ptr, sx_ptr, sw_ptr, part_ptr, lock_ptr, o_ptr, M, N, K,
            xm, xk, sxm, sxk, swn, swk, ps, pn, pm, om, on,
            BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
            GROUPS_PER_SPLIT: tl.constexpr, SPLIT_K: tl.constexpr, NUM_STAGES: tl.constexpr):
    n_tile = tl.program_id(0)
    sid = tl.program_id(1)
    n0 = n_tile * BLOCK_N
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = n0 + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m < M
    n_blk = n0 // 128

    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    g0 = sid * GROUPS_PER_SPLIT
    for gg in tl.range(GROUPS_PER_SPLIT, num_stages=NUM_STAGES):
        kb = g0 + gg
        k0 = kb * BLOCK_K
        w_t = tl.load_tensor_descriptor(w_desc, [n0, k0])            # [BN, BK] fp8
        x_t = tl.load(x_ptr + offs_m[:, None] * xm + (k0 + offs_k)[None, :] * xk,
                      mask=m_mask[:, None], other=0.0)               # [BM, BK] fp8
        dot = tl.dot(w_t, tl.trans(x_t), out_dtype=tl.float32)       # [BN, BM]
        sx = tl.load(sx_ptr + offs_m * sxm + kb * sxk, mask=m_mask, other=0.0)  # [BM]
        sw = tl.load(sw_ptr + n_blk * swn + kb * swk)                # scalar
        acc += dot * (sw * sx[None, :])

    if SPLIT_K == 1:
        tl.store(o_ptr + offs_n[:, None] * on + offs_m[None, :] * om,
                 acc.to(tl.bfloat16), mask=m_mask[None, :])
        return
    tl.store(part_ptr + sid * ps + offs_n[:, None] * pn + offs_m[None, :] * pm, acc,
             mask=m_mask[None, :])
    arrived = tl.atomic_add(lock_ptr + n_tile, 1, sem="acq_rel", scope="gpu")
    if arrived == SPLIT_K - 1:
        red = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
        for s in tl.static_range(SPLIT_K):
            red += tl.load(part_ptr + s * ps + offs_n[:, None] * pn + offs_m[None, :] * pm,
                           mask=m_mask[None, :], other=0.0)
        tl.store(o_ptr + offs_n[:, None] * on + offs_m[None, :] * om,
                 red.to(tl.bfloat16), mask=m_mask[None, :])
        tl.store(lock_ptr + n_tile, 0)


_LOCK = {}
def lock(dev, n):
    k = (dev.index or 0, n)
    if k not in _LOCK: _LOCK[k] = torch.zeros(n, dtype=torch.int32, device=dev)
    return _LOCK[k]


def run(inp, BN, SK, warps, stages, ldg_stages):
    x = inp["x_fp8"]; w = inp["w_fp8"]; sx = inp["x_scale"]; sw = inp["w_scale"]
    M, K = x.shape; N = w.shape[0]
    dev = x.device
    BK = 128
    groups = K // BK
    gps = groups // SK
    ntiles = N // BN
    BM = max(16, triton.next_power_of_2(M))
    out = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
    w_desc = TensorDescriptor.from_tensor(w, [BN, BK])
    if SK == 1:
        part = out; lk = out; ps = pn = pm = 0
    else:
        part = torch.empty((SK, N, M), dtype=torch.float32, device=dev)
        lk = lock(dev, ntiles); ps, pn, pm = part.stride()
    _tma_sk[(ntiles, SK)](
        w_desc, x, sx, sw, part, lk, out, M, N, K,
        x.stride(0), x.stride(1), sx.stride(0), sx.stride(1), sw.stride(0), sw.stride(1),
        ps, pn, pm, out.stride(0), out.stride(1),
        BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK, GROUPS_PER_SPLIT=gps, SPLIT_K=SK,
        NUM_STAGES=ldg_stages, num_warps=warps, num_stages=stages)
    return out


def cd(a, b):
    a = a.double(); b = b.double()
    return (((a - b) ** 2).sum() / ((a ** 2).sum() + (b ** 2).sum())).item()


def main():
    # TMA on-device descriptor scratch needs a registered allocator in Triton 3.6.
    triton.set_allocator(lambda size, align, stream: torch.empty(size, dtype=torch.int8, device="cuda"))
    dev = torch.device("cuda:0")
    CEIL = {16: 7.1296, 32: 7.266986667}
    GROUPS = 2048 // 128
    #      BN, SK, warps, stages, ldg(K-loop stages)
    cfgs = [(32,2,2,4,4),(32,2,2,5,5),(32,2,2,6,6),(32,2,2,7,7),(32,2,3,5,5),
            (32,2,3,6,6),(32,2,2,6,8),(32,2,2,5,7),(32,2,4,6,6),(32,2,2,8,8),
            (32,2,2,4,6),(32,2,3,4,4),(32,2,2,5,6),(32,2,2,6,7),(32,2,2,4,5)]
    for M in (16, 32):
        inp = ops.build_inputs("index_q_upproj", "decode", M, device=dev, seed=0)
        ref = ops.reference("index_q_upproj", "decode",
                            {k: (v.clone() if torch.is_tensor(v) else v) for k, v in inp.items()}).clone()
        print(f"\n== M={M} ==")
        for BN, SK, warps, stages, ldg in cfgs:
            if GROUPS % SK:
                continue
            try:
                out = run(inp, BN, SK, warps, stages, ldg)
                torch.cuda.synchronize(); d = cd(out, ref)
                s = [tmg.time_runnable(lambda: run(inp, BN, SK, warps, stages, ldg),
                                       warmup=3, rep=30, device=dev) for _ in range(6)]
                us = statistics.median(s) * 1e3
                byts = ops.cost("index_q_upproj", "decode", M)[1]
                hbm = byts / (us * 1e-6) / 8e12
                tag = "  <<<15%" if (us < CEIL[M] and d < 5e-6) else (" DIFF!" if d >= 5e-6 else "")
                print(f"  BN={BN:4d} SK={SK} w{warps} s{stages} ldg{ldg}: {us:7.3f}us {hbm*100:6.2f}%  diff={d:.1e}{tag}")
            except Exception as e:
                print(f"  BN={BN} SK={SK} w{warps} s{stages} ldg{ldg}: ERR {type(e).__name__}: {str(e)[:72]}")


if __name__ == "__main__":
    main()
