"""Standalone profiler for stock FlashMLA sparse prefill (glm52/dsa_prefill_attn).

Builds the EXACT frozen inputs via glm52_ops.build_inputs('dsa_attn','prefill',M,S,seed=0)
and calls stock sgl_kernel.flash_mla.flash_mla_sparse_fwd. Reads the reference only;
never edits the harness. Used under nsys (single-launch check) and ncu (occupancy/
throughput/stall evidence).

Usage:
    python profile_dsa.py --M 1024 [--iters N] [--warmup N]
"""
from __future__ import annotations
import argparse, os, sys

# Harness root from the task-exposed env var (KDA_HARNESS_ROOT), with the known default as
# fallback, so the committed reproduction command works outside the author's workstation.
HARNESS = os.environ.get("KDA_HARNESS_ROOT", "/home/qinhaiyan/Kernel-Harness")
_HARNESS_PKG = os.path.join(HARNESS, "testbench", "harness")  # dir holding glm52_ops
if not os.path.isdir(_HARNESS_PKG):
    raise RuntimeError(
        f"Kernel-Harness not found at {HARNESS} (looked for {_HARNESS_PKG}). "
        "Set KDA_HARNESS_ROOT to your harness checkout.")
sys.path.insert(0, _HARNESS_PKG)

import torch
import glm52_ops
from sgl_kernel.flash_mla import flash_mla_sparse_fwd


def build(M, S, seed=0):
    return glm52_ops.build_inputs("dsa_attn", "prefill", M, S, device="cuda:0", seed=seed)


def call(inp):
    return flash_mla_sparse_fwd(inp["q"], inp["kv"], inp["indices"],
                                inp["sm_scale"], inp["d_v"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--M", type=int, default=1024)
    ap.add_argument("--S", type=int, default=65536)
    ap.add_argument("--iters", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--time", action="store_true", help="CUDA-event span timing")
    args = ap.parse_args()

    inp = build(args.M, args.S, args.seed)
    for _ in range(args.warmup):
        call(inp)
    torch.cuda.synchronize()

    if args.time:
        # warm-L2 CUDA-event span (probe only; gate is CUPTI cold-L2)
        n = max(args.iters, 20)
        s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(n):
            call(inp)
        e.record(); torch.cuda.synchronize()
        print(f"M={args.M} warm-L2 event span: {s.elapsed_time(e)/n*1e3:.3f} us/call")
        return

    for _ in range(args.iters):
        call(inp)
    torch.cuda.synchronize()
    print(f"M={args.M} done ({args.iters} iters)")


if __name__ == "__main__":
    main()
