#!/usr/bin/env python3
"""Gate-accurate floor probe: times probe kernels with the harness's OWN CUPTI
timer (testbench/harness/timing.py) — the exact device-span protocol the gate
uses (max(kernel.end)-min(kernel.start), no host launch overhead, L2 flushed).

This removes the ~5-14us host-side offset that inflated the CUDA-event probe and
gives the true reachability floor as the gate would score it.

Ceilings (strict >40%): M16 < 12.533760 us, M32 < 25.067520 us  (both == 3.2 TB/s).
"""
from __future__ import annotations
import os, sys, statistics
HARNESS = os.environ.get("KDA_HARNESS_ROOT", "/home/qinhaiyan/Kernel-Harness")
sys.path.insert(0, os.path.join(HARNESS, "testbench", "harness"))
import torch, triton, triton.language as tl, glm52_ops
from timing import bench_gpu_time_with_cupti

DEV = torch.device("cuda:0")
NUM_SMS = torch.cuda.get_device_properties(DEV).multi_processor_count
CEIL = {16: 12.533760, 32: 25.067520}


def cupti_us(fn, warmup=10, rep=60):
    return statistics.median(bench_gpu_time_with_cupti(fn, warmup=warmup, rep=rep,
                                                       cold_l2_cache=True)) * 1e3


@triton.jit
def _sumk(src, out, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0); np = tl.num_programs(0)
    acc = 0.0; i = pid * BLOCK
    while i < n:
        o = i + tl.arange(0, BLOCK)
        acc += tl.sum(tl.load(src + o, mask=o < n, other=0.0).to(tl.float32))
        i += np * BLOCK
    tl.store(out + pid, acc)


def contig_us(nbytes, grid_mult=8, BLOCK=2048):
    n = int(nbytes // 2)
    src = torch.randn(n, dtype=torch.bfloat16, device=DEV)
    grid = NUM_SMS * grid_mult
    out = torch.zeros(grid, dtype=torch.float32, device=DEV)
    # torch.sum (trusted near-peak) and the tuned triton kernel; report the faster
    a = cupti_us(lambda: torch.sum(src))
    b = cupti_us(lambda: _sumk[(grid,)](src, out, n, BLOCK=BLOCK))
    return min(a, b)


@triton.jit
def _gath(kv, idx, out, CHUNK, DQK, s_kv, s_idx, BLOCK_D: tl.constexpr):
    pm = tl.program_id(0); ps = tl.program_id(1)
    d = tl.arange(0, BLOCK_D); dm = d < DQK
    acc = 0.0; base = pm * s_idx + ps * CHUNK
    for r in range(0, CHUNK):
        row = tl.load(idx + base + r)
        acc += tl.sum(tl.load(kv + row * s_kv + d, mask=dm, other=0.0).to(tl.float32))
    tl.store(out + pm * tl.num_programs(1) + ps, acc)


def gather_us(inp, splits, BLOCK_D=1024):
    kv = inp["kv"].view(glm52_ops.DEFAULT_S, glm52_ops.D_QK)
    idx = inp["indices"].view(-1, glm52_ops.TOPK).contiguous()
    M = idx.shape[0]; CHUNK = glm52_ops.TOPK // splits
    out = torch.zeros(M * splits, dtype=torch.float32, device=DEV)
    grid = (M, splits)
    fn = lambda: _gath[grid](kv, idx, out, CHUNK, glm52_ops.D_QK,
                             kv.stride(0), idx.stride(0), BLOCK_D=BLOCK_D)
    return cupti_us(fn), M * splits


def pct(us, M):
    b = glm52_ops.cost("dsa_attn", "decode", M, glm52_ops.DEFAULT_S)[1]
    return b / (us * 1e-6) / 8.0e12 * 100.0


if __name__ == "__main__":
    print(f"# CUPTI gate-protocol timing. SMs={NUM_SMS}, "
          f"L2={torch.cuda.get_device_properties(DEV).L2_cache_size/1e6:.0f}MB")
    # tiny reference: near-empty single kernel (the gate-protocol span floor W1)
    e = cupti_us(lambda: _sumk[(1,)](torch.zeros(1, device=DEV),
                                     torch.zeros(1, device=DEV), 1, BLOCK=1))
    print(f"# gate-protocol near-empty kernel span floor ~ {e:.3f}us\n")
    print("## Cold-L2 contiguous BW-vs-size (gate protocol):")
    print(f"{'MB':>7} {'us':>8} {'TB/s':>7} {'%peak':>7}")
    for mb in (10, 20, 30, 40, 48, 64, 80, 128, 256):
        us = contig_us(mb * 1e6)
        tbs = mb * 1e6 / (us * 1e-6) / 1e12
        print(f"{mb:>7} {us:>8.3f} {tbs:>7.3f} {tbs/8*100:>6.1f}%")
    for M in (16, 32):
        inp = glm52_ops.build_inputs("dsa_attn", "decode", M, glm52_ops.DEFAULT_S,
                                     DEV, glm52_ops.DEFAULT_SEED)
        b = glm52_ops.cost("dsa_attn", "decode", M, glm52_ops.DEFAULT_S)[1]
        dr = int(torch.unique(inp["indices"].view(-1).to(torch.int64)).numel())
        dmb = dr * glm52_ops.D_QK * 2 / 1e6
        print(f"\n=== M={M}  model_bytes={b/1e6:.2f}MB  ceiling<{CEIL[M]:.3f}us ===")
        print(f"    distinct rows {dr}  ({dmb:.1f}MB distinct KV working set)")
        idl = contig_us(dmb * 1e6)
        print(f"    ideal contiguous read of {dmb:.1f}MB distinct: {idl:.3f}us "
              f"-> model-HBM {pct(idl, M):.1f}%  {'PASS' if idl < CEIL[M] else 'FAIL'}40%")
        for sp_ in ([16, 32, 64, 128] if M == 16 else [8, 16, 32, 64]):
            g, ncta = gather_us(inp, sp_)
            print(f"    gather splits={sp_:3d} grid={ncta:4d}: {g:.3f}us "
                  f"-> model-HBM {pct(g, M):.1f}%  {'PASS' if g < CEIL[M] else 'FAIL'}40%")
