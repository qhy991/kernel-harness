"""Which part of the quant epilogue costs the 4-6 us?

floor_probe.py showed the byte pattern costs 9.26 us at M=1024 and that adding
the full-row fp32 reduction is free, so the gap is entirely in the epilogue.
Peel it one step at a time; each probe adds exactly one mechanism.

  P0 norm      row reduction, store residual, store fp8            (the floor)
  P1 +weight   y = x*rms*w                                          (the 12 KB row read)
  P2 +bf16     yb = bf16(y)                                         (the double-round)
  P3 +amax     per-group amax over axis=1 -> scale -> quantise      (cross-lane reduce)
  P4 +pack     reshape/shift/sum into int32, column-major store     (== the candidate)
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ops = _load("_glm52_ops", REPO / "testbench/harness/glm52_ops.py")
tb_timing = _load("_tb_timing", REPO / "testbench/harness/timing.py")
from fused_nq import (fused_add_rmsnorm_quant, make_scale_buffers,  # noqa: E402
                      split_groups)

device = torch.device("cuda:0")
FP8_MAX = tl.constexpr(448.0)
QEPS = tl.constexpr(1e-10)


@triton.jit
def _probe(H, R, W, Q, S, eps, n_rows, s_stride,
           K: tl.constexpr, NG0: tl.constexpr, NG1: tl.constexpr,
           LEVEL: tl.constexpr):
    row = tl.program_id(0)
    if row < n_rows:
        base = row.to(tl.int64) * K
        i0 = tl.arange(0, NG0)[:, None] * 128 + tl.arange(0, 128)[None, :]
        h = tl.load(H + base + i0).to(tl.float32)
        r = tl.load(R + base + i0).to(tl.float32)
        x0 = h + r
        tl.store(R + base + i0, x0.to(tl.bfloat16))
        ssq = tl.sum(x0 * x0)
        i1 = (NG0 * 128 + tl.arange(0, NG1)[:, None] * 128
              + tl.arange(0, 128)[None, :])
        h1 = tl.load(H + base + i1).to(tl.float32)
        r1 = tl.load(R + base + i1).to(tl.float32)
        x1 = h1 + r1
        tl.store(R + base + i1, x1.to(tl.bfloat16))
        ssq += tl.sum(x1 * x1)
        rms = 1.0 / tl.sqrt(ssq / K + eps)

        _epi(W, Q, S, x0, rms, base, i0, i0, row, s_stride, 0, NG0, LEVEL)
        _epi(W, Q, S, x1, rms, base, i1, i1, row, s_stride, NG0 // 4, NG1, LEVEL)


@triton.jit
def _epi(W, Q, S, x, rms, base, qi, ci, row, s_stride, pack_base,
         NG: tl.constexpr, LEVEL: tl.constexpr):
    if LEVEL == 0:
        tl.store(Q + base + qi, (x * rms).to(tl.float8e4nv))
    else:
        w = tl.load(W + ci).to(tl.float32)
        y = x * rms * w
        if LEVEL == 1:
            tl.store(Q + base + qi, y.to(tl.float8e4nv))
        else:
            yb = y.to(tl.bfloat16).to(tl.float32)
            if LEVEL == 2:
                tl.store(Q + base + qi, yb.to(tl.float8e4nv))
            else:
                amax = tl.maximum(tl.max(tl.abs(yb), axis=1), QEPS)
                t = (amax * (1.0 / FP8_MAX)).to(tl.uint32, bitcast=True)
                e = (((t >> 23) & 0xFF).to(tl.int32) - 127
                     + ((t & 0x7FFFFF) != 0).to(tl.int32))
                scale = (((127 - e).to(tl.uint32)) << 23).to(tl.float32, bitcast=True)
                q = tl.minimum(tl.maximum(yb * scale[:, None], -FP8_MAX), FP8_MAX)
                tl.store(Q + base + qi, q.to(tl.float8e4nv))
                if LEVEL == 3:
                    # store the raw exponents row-major: no reshape, no transpose
                    tl.store(S + row * 64 + pack_base * 4 + tl.arange(0, NG),
                             (e + 127))
                else:
                    npack: tl.constexpr = NG // 4
                    eb = tl.reshape((e + 127).to(tl.uint32), (npack, 4))
                    packed = tl.sum(
                        eb << (8 * tl.arange(0, 4)).to(tl.uint32)[None, :], axis=1)
                    prow = pack_base + tl.arange(0, npack)
                    tl.store(S + prow * s_stride + row, packed.to(tl.int32))


LABEL = {0: "P0 norm", 1: "P1 +weight", 2: "P2 +bf16", 3: "P3 +amax", 4: "P4 +pack"}

print(f"{'M':>6} {'probe':12s} {'nw':>3} {'us':>8} {'delta_vs_prev':>14}")
for M in (1024, 4096):
    inputs = ops.build_inputs("norm_quant_qkv", "prefill", M, ops.DEFAULT_S, device, 0)
    K = inputs["K"]
    hidden, residual, w = inputs["hidden"], inputs["residual"], inputs["norm_weight"]
    eps = inputs["eps"]
    x_fp8 = torch.empty((M, K), device=device, dtype=torch.float8_e4m3fn)
    s_base, s_view = make_scale_buffers(M, K, device)
    s_wide = torch.empty((M, 64), device=device, dtype=torch.int32)
    ng0, ng1 = split_groups(K // 128)

    for nw in (4, 8):
        prev = None
        for lvl in range(5):
            tgt = s_wide if lvl == 3 else s_base
            us = tb_timing.time_runnable(
                lambda: _probe[(M,)](hidden, residual, w, x_fp8, tgt, eps, M,
                                     s_base.stride(0), K=K, NG0=ng0, NG1=ng1,
                                     LEVEL=lvl, num_warps=nw),
                warmup=10, rep=40, device=device) * 1e3
            d = "" if prev is None else f"{us-prev:+8.3f}"
            print(f"{M:6d} {LABEL[lvl]:12s} {nw:3d} {us:8.3f} {d:>14}")
            prev = us
        print()
