#!/usr/bin/env python3
"""Gather-BW ceiling: the fastest one can pull the gathered KV rows (the
irreducible read of any correct sparse-MLA kernel), measured with MAXIMAL memory
parallelism so it is a true ceiling, not a latency-bound artifact.

Flattens all M*topk index slots into one row-read list, distributes it across a
large grid (many programs, few rows each, vectorized 576-wide loads), reduces to
a scalar. This is a pure read of exactly the rows the attention must touch — no
compute, no combine. If this cannot clear the 40% scored ceiling, no attention
kernel (fork or otherwise) can. Timed with the gate's CUPTI protocol.

Also measures the "distinct-only" variant (each distinct row once) = the perfect-
L2-dedup floor, and the "all-slots" variant (M*topk reads) = the no-dedup case.

Ceilings: M16 < 12.533760us, M32 < 25.067520us  (== 3.2 TB/s of the 40/80MB model).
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
def _rowgather(kv, rows, out, n_rows, DQK, s_kv, ROWS_PER: tl.constexpr,
               BLOCK_D: tl.constexpr):
    pid = tl.program_id(0)
    d = tl.arange(0, BLOCK_D); dm = d < DQK
    acc = tl.zeros([BLOCK_D], dtype=tl.float32)
    r0 = pid * ROWS_PER
    for j in range(0, ROWS_PER):
        r = r0 + j
        row = tl.load(rows + r, mask=r < n_rows, other=0)
        v = tl.load(kv + row * s_kv + d, mask=dm & (r < n_rows), other=0.0)
        acc += v.to(tl.float32)
    tl.store(out + pid * BLOCK_D + d, acc, mask=dm)


def gather_ceiling(kv, row_list, rows_per, block_d=1024):
    n = row_list.numel()
    grid = (n + rows_per - 1) // rows_per
    out = torch.zeros(grid * block_d, dtype=torch.float32, device=DEV)
    fn = lambda: _rowgather[(grid,)](kv, row_list, out, n, glm52_ops.D_QK,
                                     kv.stride(0), ROWS_PER=rows_per, BLOCK_D=block_d)
    return cupti_us(fn), grid


def pct(us, M):
    b = glm52_ops.cost("dsa_attn", "decode", M, glm52_ops.DEFAULT_S)[1]
    return b / (us * 1e-6) / 8.0e12 * 100.0


if __name__ == "__main__":
    print(f"# gather-BW ceiling, CUPTI gate protocol, SMs={NUM_SMS}")
    for M in (16, 32):
        inp = glm52_ops.build_inputs("dsa_attn", "decode", M, glm52_ops.DEFAULT_S,
                                     DEV, glm52_ops.DEFAULT_SEED)
        kv = inp["kv"].view(glm52_ops.DEFAULT_S, glm52_ops.D_QK)
        allslots = inp["indices"].view(-1).to(torch.int32).contiguous()      # M*topk
        distinct = torch.unique(inp["indices"].view(-1).to(torch.int64)).to(torch.int32).contiguous()
        print(f"\n=== M={M}  ceiling<{CEIL[M]:.3f}us  "
              f"(all-slots {allslots.numel()}, distinct {distinct.numel()}) ===")
        for name, rows in (("distinct-once(perfect-dedup)", distinct),
                           ("all-slots(no-dedup)", allslots)):
            best = None
            for rp in (2, 4, 8, 16):
                us, grid = gather_ceiling(kv, rows, rp)
                if best is None or us < best[0]:
                    best = (us, rp, grid)
            us, rp, grid = best
            print(f"    {name:32s}: {us:7.3f}us (best rows_per={rp}, grid={grid}) "
                  f"-> scored {pct(us, M):5.1f}%  {'PASS' if us < CEIL[M] else 'FAIL'}40%")
