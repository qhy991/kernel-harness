"""Kernel-floor probe: bound the ACHIEVABLE pack contribution to the device-kernel span.
The pack must (a) survive at least one kernel launch and (b) write the ~0.77 MB packed weight
scale. This measures both floors with the harness's own cold-L2 device-kernel-median timer.
"""
from __future__ import annotations
import sys, os, statistics
HARNESS = "/home/qinhaiyan/Kernel-Harness/testbench/harness"
sys.path[:] = [p for p in sys.path if p and os.path.realpath(p) != os.path.realpath(HARNESS)]
sys.path.append(HARNESS)
import torch  # noqa: E402
import timing as tb_timing  # noqa: E402

DEV = "cuda"; REPEAT, WARMUP, REP = 10, 3, 30
def auth_us(fn, setup):
    return statistics.median(tb_timing.time_runnable(fn, setup=setup, warmup=WARMUP, rep=REP, device=DEV)
                             for _ in range(REPEAT)) * 1e3

# 1) minimal single-kernel launch floor: zero a tiny int32 tensor (one small kernel)
tiny = torch.empty(32, dtype=torch.int32, device=DEV)
min_kernel = auth_us(lambda a: a.zero_(), lambda: tiny.clone())

# 2) bandwidth floor to WRITE ~0.77 MB int32 (the packed weight-scale size [6144,32]) via one copy
src = torch.randint(0, 2**31 - 1, (6144, 32), dtype=torch.int32, device=DEV)
dst = torch.empty_like(src)
write_077 = auth_us(lambda a: a[1].copy_(a[0]), lambda: [src, dst.clone()])

# 3) same but a pure fill (no read) — closer to what the pack stores
fill_077 = auth_us(lambda a: a.fill_(7), lambda: torch.empty(6144, 32, dtype=torch.int32, device=DEV))

# 4) vectorized elementwise over 0.77MB (adds compute) to gauge a realistic dense pack lower bound
vecop = auth_us(lambda a: a.add_(1), lambda: src.clone())

print(f"min_kernel_floor (zero 32 int32)      : {min_kernel:.3f} us")
print(f"write_0.77MB (copy 6144x32 int32)     : {write_077:.3f} us")
print(f"fill_0.77MB  (fill 6144x32 int32)      : {fill_077:.3f} us")
print(f"vecop_0.77MB (add_ 6144x32 int32)      : {vecop:.3f} us")
print()
print(f"=> achievable pack floor ~ max(min_kernel, write_0.77MB) "
      f"= {max(min_kernel, write_077):.3f} us (before any gap)")
print(f"   M=16 pack+gap budget <= 0.891 us ; M=32 pack+gap budget <= 0.573 us")
