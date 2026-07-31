"""The measured floor for identity 1, and where the fused kernel sits against it.

Three probes with strictly increasing content, all on the real tensors and the
real shapes, so the cost of each *mechanism* is isolated rather than modelled:

  stream   read h, read r, write r(bf16), write q(fp8)   — the fused kernel's exact
           byte pattern with NO row reduction, NO weight, NO per-group amax.
           This is the floor: no correct kernel can beat it.
  norm     + the fp32 row sum-of-squares and the rsqrt (registers now hold the row)
  full     + weight load, bf16 round, per-group ue8m0 amax/scale/pack == the candidate

If ``full`` is already at ``stream``, identity 1 is finished and the remaining
region gap is not reachable by making this kernel better.
"""
from __future__ import annotations

import importlib.util
import statistics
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
from sgl_kernel import fused_add_rmsnorm  # noqa: E402
from sglang.srt.layers.quantization import fp8_kernel as fk  # noqa: E402
from sglang.jit_kernel.per_token_group_quant_8bit_v2 import (  # noqa: E402
    per_token_group_quant_8bit_v2)

device = torch.device("cuda:0")


@triton.jit
def _stream_floor(H, R, Q, n_rows, K: tl.constexpr,
                  NG0: tl.constexpr, NG1: tl.constexpr):
    """Identical traffic, zero cross-lane work."""
    row = tl.program_id(0)
    if row < n_rows:
        base = row.to(tl.int64) * K
        i0 = tl.arange(0, NG0)[:, None] * 128 + tl.arange(0, 128)[None, :]
        h = tl.load(H + base + i0).to(tl.float32)
        r = tl.load(R + base + i0).to(tl.float32)
        x = h + r
        tl.store(R + base + i0, x.to(tl.bfloat16))
        tl.store(Q + base + i0, x.to(tl.float8e4nv))
        if NG1 > 0:
            i1 = (NG0 * 128 + tl.arange(0, NG1)[:, None] * 128
                  + tl.arange(0, 128)[None, :])
            h1 = tl.load(H + base + i1).to(tl.float32)
            r1 = tl.load(R + base + i1).to(tl.float32)
            x1 = h1 + r1
            tl.store(R + base + i1, x1.to(tl.bfloat16))
            tl.store(Q + base + i1, x1.to(tl.float8e4nv))


@triton.jit
def _norm_floor(H, R, Q, eps, n_rows, K: tl.constexpr,
                NG0: tl.constexpr, NG1: tl.constexpr):
    """+ the row reduction: the whole fp32 row must stay live across it."""
    row = tl.program_id(0)
    if row < n_rows:
        base = row.to(tl.int64) * K
        i0 = tl.arange(0, NG0)[:, None] * 128 + tl.arange(0, 128)[None, :]
        h = tl.load(H + base + i0).to(tl.float32)
        r = tl.load(R + base + i0).to(tl.float32)
        x0 = h + r
        tl.store(R + base + i0, x0.to(tl.bfloat16))
        ssq = tl.sum(x0 * x0)
        if NG1 > 0:
            i1 = (NG0 * 128 + tl.arange(0, NG1)[:, None] * 128
                  + tl.arange(0, 128)[None, :])
            h1 = tl.load(H + base + i1).to(tl.float32)
            r1 = tl.load(R + base + i1).to(tl.float32)
            x1 = h1 + r1
            tl.store(R + base + i1, x1.to(tl.bfloat16))
            ssq += tl.sum(x1 * x1)
        rms = 1.0 / tl.sqrt(ssq / K + eps)
        tl.store(Q + base + i0, (x0 * rms).to(tl.float8e4nv))
        if NG1 > 0:
            tl.store(Q + base + i1, (x1 * rms).to(tl.float8e4nv))


def stream_bw(nbytes=int(512e6)):
    n = nbytes // 2
    a = torch.empty(n, dtype=torch.bfloat16, device=device)
    b = torch.empty(n, dtype=torch.bfloat16, device=device)
    for _ in range(5):
        b.copy_(a)
    torch.cuda.synchronize()
    ts = []
    for _ in range(20):
        s, e = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        s.record(); b.copy_(a); e.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return (2 * n * 2) / (statistics.median(ts) * 1e-3)


BW = stream_bw()
print(f"independent stream rate (>L2 bf16 copy): {BW/1e12:.3f} TB/s\n")
print(f"{'M':>6} {'probe':10s} {'nw':>3} {'us':>8} {'TB/s':>7} {'%stream':>8}")

for M in (1024, 2048, 4096):
    inputs = ops.build_inputs("norm_quant_qkv", "prefill", M, ops.DEFAULT_S, device, 0)
    K = inputs["K"]
    hidden, residual, w = inputs["hidden"], inputs["residual"], inputs["norm_weight"]
    eps, gsz = inputs["eps"], inputs["group_size"]
    x_fp8 = torch.empty((M, K), device=device, dtype=torch.float8_e4m3fn)
    s_base, s_view = make_scale_buffers(M, K, device)
    ng0, ng1 = split_groups(K // 128)
    B = 2
    by = M * (3 * K * B + K + (K // 128) * 4)          # fused byte model

    def t(fn):
        return tb_timing.time_runnable(fn, warmup=10, rep=50, device=device) * 1e3

    def show(label, us, nw="-"):
        bw = by / (us * 1e-6)
        print(f"{M:6d} {label:10s} {str(nw):>3} {us:8.3f} {bw/1e12:7.3f} "
              f"{100*bw/BW:7.1f}%")
        return us

    best = {}
    for nw in (4, 8, 16):
        us = t(lambda: _stream_floor[(M,)](hidden, residual, x_fp8, M, K=K,
                                           NG0=ng0, NG1=ng1, num_warps=nw))
        best.setdefault("stream", (1e9, None))
        if us < best["stream"][0]:
            best["stream"] = (us, nw)
        show("stream", us, nw)
    for nw in (4, 8, 16):
        us = t(lambda: _norm_floor[(M,)](hidden, residual, x_fp8, eps, M, K=K,
                                         NG0=ng0, NG1=ng1, num_warps=nw))
        best.setdefault("norm", (1e9, None))
        if us < best["norm"][0]:
            best["norm"] = (us, nw)
        show("norm", us, nw)
    for nw in (4, 8, 16):
        us = t(lambda: fused_add_rmsnorm_quant(hidden, residual, w, eps, x_fp8,
                                               s_base, s_view, num_warps=nw))
        best.setdefault("full", (1e9, None))
        if us < best["full"][0]:
            best["full"] = (us, nw)
        show("full", us, nw)

    t_stock = (t(lambda: fused_add_rmsnorm(hidden, residual, w, eps))
               + t(lambda: per_token_group_quant_8bit_v2(
                   hidden, x_fp8, s_view, gsz, 1e-10, fk.fp8_min, fk.fp8_max,
                   scale_ue8m0=True, fuse_silu_and_mul=False, masked_m=None)))
    print(f"{M:6d} {'stock pair':10s} {'-':>3} {t_stock:8.3f}")
    print(f"       -> floor {best['stream'][0]:.2f}us (nw={best['stream'][1]}), "
          f"+reduction {best['norm'][0]:.2f}us (nw={best['norm'][1]}), "
          f"full {best['full'][0]:.2f}us (nw={best['full'][1]});  "
          f"headroom left in this kernel = "
          f"{best['full'][0]-best['stream'][0]:.2f}us\n")
