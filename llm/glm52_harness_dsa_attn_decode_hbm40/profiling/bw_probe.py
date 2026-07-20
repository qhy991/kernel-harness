#!/usr/bin/env python3
"""Trustworthy cold-L2 bandwidth-ceiling + gather-floor probe.

Fixes floor_probe.py's register-bound kernels. Uses torch reductions (near-peak
BW, single kernel) as the trusted contiguous ceiling, sweeps transfer sizes to
characterize B200's cold-L2 BW-vs-size curve, and a scalar-accumulator Triton
gather for the realistic indexed floor. Subtracts the empty-launch baseline.

Ceilings (strict >40%): M16 < 12.533760 us, M32 < 25.067520 us. Both == 3.2 TB/s.
"""
from __future__ import annotations
import os, statistics, sys
HARNESS = os.environ.get("KDA_HARNESS_ROOT", "/home/qinhaiyan/Kernel-Harness")
sys.path.insert(0, os.path.join(HARNESS, "testbench", "harness"))
import torch, triton, triton.language as tl, glm52_ops

DEV = torch.device("cuda:0")
NUM_SMS = torch.cuda.get_device_properties(DEV).multi_processor_count
CEIL = {16: 12.533760, 32: 25.067520}


def cold_time(fn, iters=60, flush_mb=256):
    flush = torch.empty(int(flush_mb * 1024 * 1024), dtype=torch.int8, device=DEV)
    for _ in range(8):
        fn()
    torch.cuda.synchronize()
    st = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    sp = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        flush.zero_()
        st[i].record(); fn(); sp[i].record()
    torch.cuda.synchronize()
    t = sorted(st[i].elapsed_time(sp[i]) * 1e3 for i in range(iters))
    return statistics.median(t)


@triton.jit
def _noop(x):
    pass


def empty_us():
    return cold_time(lambda: _noop[(1,)](0))


# scalar-accumulator contiguous read (Triton), grid-stride, tiny register state
@triton.jit
def _sumk(src, out, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0); np = tl.num_programs(0)
    acc = 0.0
    i = pid * BLOCK
    while i < n:
        o = i + tl.arange(0, BLOCK)
        acc += tl.sum(tl.load(src + o, mask=o < n, other=0.0).to(tl.float32))
        i += np * BLOCK
    tl.store(out + pid, acc)


def contig_us(nbytes, use_torch=True):
    n = int(nbytes // 2)
    src = torch.randn(n, dtype=torch.bfloat16, device=DEV)
    if use_torch:
        return cold_time(lambda: torch.sum(src))
    grid = NUM_SMS * 8
    out = torch.zeros(grid, dtype=torch.float32, device=DEV)
    return cold_time(lambda: _sumk[(grid,)](src, out, n, BLOCK=2048))


# scalar-accumulator gather: each program reads CHUNK rows (D_QK dims) -> scalar
@triton.jit
def _gath(kv, idx, out, CHUNK, DQK, s_kv, s_idx, BLOCK_D: tl.constexpr):
    pm = tl.program_id(0); ps = tl.program_id(1)
    d = tl.arange(0, BLOCK_D); dm = d < DQK
    acc = 0.0
    base = pm * s_idx + ps * CHUNK
    for r in range(0, CHUNK):
        row = tl.load(idx + base + r)
        acc += tl.sum(tl.load(kv + row * s_kv + d, mask=dm, other=0.0).to(tl.float32))
    tl.store(out + pm * tl.num_programs(1) + ps, acc)


def gather_us(inp, splits):
    kv = inp["kv"].view(glm52_ops.DEFAULT_S, glm52_ops.D_QK)
    idx = inp["indices"].view(-1, glm52_ops.TOPK).contiguous()
    M = idx.shape[0]; CHUNK = glm52_ops.TOPK // splits
    out = torch.zeros(M * splits, dtype=torch.float32, device=DEV)
    grid = (M, splits)
    fn = lambda: _gath[grid](kv, idx, out, CHUNK, glm52_ops.D_QK,
                             kv.stride(0), idx.stride(0), BLOCK_D=1024)
    return cold_time(fn), M * splits


def pct(us, M):
    b = glm52_ops.cost("dsa_attn", "decode", M, glm52_ops.DEFAULT_S)[1]
    return b / (us * 1e-6) / 8.0e12 * 100.0


if __name__ == "__main__":
    e = empty_us()
    print(f"# B200 SMs={NUM_SMS}. empty-launch baseline p50={e:.3f}us (subtracted as 'net')")
    print("\n## Cold-L2 contiguous BW-vs-size (torch.sum, trusted near-peak):")
    print(f"{'MB':>7} {'us':>8} {'net_us':>8} {'TB/s':>7} {'%peak':>7}")
    for mb in (10, 20, 30, 40, 48, 64, 80, 128, 256):
        us = contig_us(mb * 1e6)
        net = max(us - e, 1e-3)
        tbs = mb * 1e6 / (net * 1e-6) / 1e12
        print(f"{mb:>7} {us:>8.3f} {net:>8.3f} {tbs:>7.3f} {tbs/8*100:>6.1f}%")
    for M in (16, 32):
        inp = glm52_ops.build_inputs("dsa_attn", "decode", M, glm52_ops.DEFAULT_S,
                                     DEV, glm52_ops.DEFAULT_SEED)
        b = glm52_ops.cost("dsa_attn", "decode", M, glm52_ops.DEFAULT_S)[1]
        dr = int(torch.unique(inp["indices"].view(-1).to(torch.int64)).numel())
        dmb = dr * glm52_ops.D_QK * 2 / 1e6
        print(f"\n=== M={M}  model_bytes={b/1e6:.2f}MB  ceiling<{CEIL[M]:.3f}us ===")
        print(f"    distinct rows {dr}  ({dmb:.1f}MB distinct KV working set)")
        # ideal: read the distinct working set once at the measured contiguous BW
        idl = contig_us(dmb * 1e6); idl_net = max(idl - e, 1e-3)
        print(f"    ideal dedup-read of {dmb:.1f}MB: {idl:.3f}us "
              f"-> model-HBM {pct(idl, M):.1f}%  {'PASS' if idl < CEIL[M] else 'FAIL'}40%")
        for sp_ in ([16, 32, 64] if M == 16 else [8, 16, 32]):
            g, ncta = gather_us(inp, sp_)
            print(f"    gather splits={sp_:2d} grid={ncta:4d}: {g:.3f}us "
                  f"-> model-HBM {pct(g, M):.1f}%  {'PASS' if g < CEIL[M] else 'FAIL'}40%")
