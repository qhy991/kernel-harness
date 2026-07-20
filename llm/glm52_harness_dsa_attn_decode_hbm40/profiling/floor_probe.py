#!/usr/bin/env python3
"""Reachability floor probe for glm52/dsa_attn_decode >40% HBM.

Measures the *irreducible memory floor* of the exact frozen problem under the
gate's cold-L2 CUDA-event span protocol, WITHOUT the attention compute. If even a
maximally-parallel pure-gather of the real KV working set cannot clear the 40%
ceiling with margin, then no attention kernel (however well forked) can — a
physical no-go. If it clears comfortably, the split-KV fork is worth building.

It only reads glm52_ops to build the exact frozen inputs; it never edits the
harness or the candidate contract.

Measurements per shape M in {16,32}:
  (A) empty-kernel span floor      (W1 floor; expect ~1.3-2us, non-binding here)
  (B) contiguous read of exactly bytes_hbm at full occupancy (raw BW ceiling)
  (C) gather-reduce of the ACTUAL indices at full occupancy (the realistic floor:
      each program reads a topk slice of one query's rows, dims D_QK, and reduces)
  (D) distinct-row count of the actual indices (confirms L2-dedup headroom)

Ceilings (strict >40%): M16 < 12.533760 us, M32 < 25.067520 us.
"""
from __future__ import annotations
import argparse, os, statistics, sys

HARNESS = os.environ.get("KDA_HARNESS_ROOT", "/home/qinhaiyan/Kernel-Harness")
sys.path.insert(0, os.path.join(HARNESS, "testbench", "harness"))

import torch
import triton
import triton.language as tl
import glm52_ops

DEV = torch.device("cuda:0")
CEIL = {16: 12.533760, 32: 25.067520}   # us, strict 40% ceilings
NUM_SMS = torch.cuda.get_device_properties(DEV).multi_processor_count


def build(M):
    return glm52_ops.build_inputs("dsa_attn", "decode", M, glm52_ops.DEFAULT_S,
                                  DEV, glm52_ops.DEFAULT_SEED)


def cold_time(fn, iters=50, flush_mb=256):
    """Median cold-L2 span (us) of fn(), matching profiling/profile_dsa.py."""
    flush = torch.empty(int(flush_mb * 1024 * 1024), dtype=torch.int8, device=DEV)
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    start = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    stop = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        flush.zero_()
        start[i].record()
        fn()
        stop[i].record()
    torch.cuda.synchronize()
    t = sorted(start[i].elapsed_time(stop[i]) * 1e3 for i in range(iters))  # us
    return t[int(0.10 * iters)], statistics.median(t), t[int(0.90 * iters)]


# ── (A) empty kernel ────────────────────────────────────────────────────────
@triton.jit
def _noop_kernel(x):
    pass


def probe_empty():
    def fn():
        _noop_kernel[(1,)](0)
    return cold_time(fn)


# ── (B) contiguous read of exactly `nbytes` at full occupancy ────────────────
@triton.jit
def _read_kernel(src, out, n_elems, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    # grid-stride over the whole buffer; each program strides the full array
    off = pid * BLOCK + tl.arange(0, BLOCK)
    step = nprog * BLOCK
    for base in range(0, n_elems, step):
        o = base + off
        acc += tl.load(src + o, mask=o < n_elems, other=0.0).to(tl.float32)
    tl.store(out + pid, tl.sum(acc))


def probe_contig(nbytes, grid_mult=4):
    n = int(nbytes // 2)                       # bf16 elements
    src = torch.randn(n, dtype=torch.bfloat16, device=DEV)
    grid = NUM_SMS * grid_mult
    out = torch.zeros(grid, dtype=torch.float32, device=DEV)
    BLOCK = 4096
    def fn():
        _read_kernel[(grid,)](src, out, n, BLOCK=BLOCK)
    return cold_time(fn)


# ── (C) gather-reduce of the actual indices at full occupancy ────────────────
@triton.jit
def _gather_kernel(kv, idx, out, TOPK, DQK, CHUNK,
                   stride_kv_row, stride_idx_m, BLOCK_D: tl.constexpr):
    pid_m = tl.program_id(0)       # query
    pid_s = tl.program_id(1)       # split
    d = tl.arange(0, BLOCK_D)
    dmask = d < DQK
    acc = tl.zeros([BLOCK_D], dtype=tl.float32)
    start = pid_s * CHUNK
    for r in range(0, CHUNK):
        row = tl.load(idx + pid_m * stride_idx_m + start + r)
        v = tl.load(kv + row * stride_kv_row + d, mask=dmask, other=0.0)
        acc += v.to(tl.float32)
    tl.store(out + (pid_m * tl.num_programs(1) + pid_s) * BLOCK_D + d, acc, mask=dmask)


def probe_gather(inp, splits):
    kv = inp["kv"].view(glm52_ops.DEFAULT_S, glm52_ops.D_QK)   # [S, 576]
    idx = inp["indices"].view(-1, glm52_ops.TOPK).contiguous() # [M, 2048]
    M = idx.shape[0]
    TOPK = glm52_ops.TOPK
    DQK = glm52_ops.D_QK
    assert TOPK % splits == 0
    CHUNK = TOPK // splits
    out = torch.zeros(M * splits * 1024, dtype=torch.float32, device=DEV)
    grid = (M, splits)
    def fn():
        _gather_kernel[grid](kv, idx, out, TOPK, DQK, CHUNK,
                             kv.stride(0), idx.stride(0), BLOCK_D=1024)
    return cold_time(fn), M * splits


def distinct_rows(inp):
    idx = inp["indices"].view(-1).to(torch.int64)
    return int(torch.unique(idx).numel())


def hbm_pct(us, M):
    b = glm52_ops.cost("dsa_attn", "decode", M, glm52_ops.DEFAULT_S)[1]
    return b / (us * 1e-6) / 8.0e12 * 100.0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=50)
    a = ap.parse_args()
    print(f"# B200 SMs={NUM_SMS}  cold-L2 span (256MB flush), median of {a.iters}")
    ep10, ep50, ep90 = probe_empty()
    print(f"(A) empty-kernel span: p50={ep50:.3f}us (p10 {ep10:.3f}/p90 {ep90:.3f})")
    for M in (16, 32):
        inp = build(M)
        b = glm52_ops.cost("dsa_attn", "decode", M, glm52_ops.DEFAULT_S)[1]
        dr = distinct_rows(inp)
        model_rows = min(glm52_ops.TOPK * M, glm52_ops.DEFAULT_S)
        print(f"\n=== M={M}  bytes_hbm={b/1e6:.2f}MB  ceiling<{CEIL[M]:.3f}us "
              f"(40%) ===")
        print(f"    distinct KV rows: {dr} (model credits {model_rows}, "
              f"dedup {model_rows/dr:.2f}x); distinct KV bytes="
              f"{dr*glm52_ops.D_QK*2/1e6:.2f}MB")
        _, c50, _ = probe_contig(b)
        print(f"(B) contiguous read {b/1e6:.1f}MB: p50={c50:.3f}us "
              f"-> {hbm_pct(c50, M):.1f}% model-HBM, "
              f"{'PASS' if c50 < CEIL[M] else 'FAIL'} 40%")
        for splits in ([8, 16, 32] if M == 16 else [4, 8, 16]):
            (g10, g50, g90), ncta = probe_gather(inp, splits)
            print(f"(C) gather splits={splits:2d} (grid={ncta} CTAs): "
                  f"p50={g50:.3f}us (p10 {g10:.3f}/p90 {g90:.3f}) "
                  f"-> {hbm_pct(g50, M):.1f}% model-HBM  "
                  f"{'PASS' if g50 < CEIL[M] else 'FAIL'}40%")
