#!/usr/bin/env python3
"""Isolate the per-call cost of the semaphore-lock zero-init (torch.zeros(1)) launch.

The fused single-launch kernel still pays one memset launch to zero its int32 lock.
This microbench times, with CUDA events over many warm iterations, the incremental
cost of that memset relative to a no-op, to decide whether eliminating it is worth a
structural change. Auxiliary tooling only.
"""
import torch

dev = torch.device("cuda:0")
N = 20000


def bench(fn, iters=N, warmup=2000):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters * 1e3  # us per call


# a) empty alloc only (no memset)
def just_empty():
    _ = torch.empty(1, dtype=torch.int32, device=dev)


# b) zeros alloc (alloc + memset launch) — what the fused kernel pays
def zeros_lock():
    _ = torch.zeros(1, dtype=torch.int32, device=dev)


# c) empty + explicit zero_ (alloc + memset, alternate form)
def empty_zero_():
    t = torch.empty(1, dtype=torch.int32, device=dev)
    t.zero_()


e = bench(just_empty)
z = bench(zeros_lock)
ez = bench(empty_zero_)
print(f"torch.empty(1,i32)          : {e:.3f} us/call")
print(f"torch.zeros(1,i32)          : {z:.3f} us/call   (memset delta ~ {z - e:.3f} us)")
print(f"empty(1,i32).zero_()        : {ez:.3f} us/call")
