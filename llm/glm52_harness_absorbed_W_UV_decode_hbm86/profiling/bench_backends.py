"""Falsification test (task5): try the best available batched SM100 FP8 BMM
backends against the frozen problem and measure their CUPTI cold-L2 span.

flashinfer.bmm_fp8 exposes backend in {cublas, cutlass, cudnn, auto}. The
reference (sgl_kernel.bmm_fp8) is the cublas/nvjet path; the CUTLASS backend is
the swap-AB/CUTLASS small-M path Codex flagged as the single most decisive test.
If none of these gets near the 1.372/1.524 us ceilings, the no-go is airtight.
"""
from __future__ import annotations
import importlib.util, statistics, sys
from pathlib import Path
import torch

HARN = Path("/home/qinhaiyan/Kernel-Harness/testbench/harness")
def _load(n):
    s = importlib.util.spec_from_file_location(f"_tb_{n}", HARN / f"{n}.py")
    m = importlib.util.module_from_spec(s); sys.modules[f"_tb_{n}"] = m; s.loader.exec_module(m); return m
ops = _load("glm52_ops"); tb = _load("timing")

import sgl_kernel, flashinfer

def calc_diff(x, y):
    x = x.double(); y = y.double()
    return (((x - y) ** 2).sum() / ((x ** 2).sum() + (y ** 2).sum())).item()

def span_us(fn, inp):
    setup = lambda: {k: (v.clone() if torch.is_tensor(v) else v) for k, v in inp.items()}
    s = [tb.time_runnable(lambda a: fn(a), setup=setup, warmup=3, rep=30, device="cuda") for _ in range(10)]
    return statistics.median(s) * 1e3

torch.cuda.set_device(0)
for M in (16, 32):
    inp = ops.build_inputs("absorbed_W_UV", "decode", M, 65536, torch.device("cuda"), 0)
    ref = ops.reference("absorbed_W_UV", "decode", inp).clone()
    A, B, As, Bs = inp["A_fp8"], inp["B_fp8"], inp["A_scale"], inp["B_scale"]
    print(f"\n===== M={M}  A{tuple(A.shape)} B{tuple(B.shape)} Bstride={B.stride()} =====")
    print(f"ceiling: M{M} < {1.371683721 if M==16 else 1.524093023:.4f} us")

    cands = []
    # reference (cublas via sgl) for span baseline
    cands.append(("sgl.bmm_fp8 (ref/cublas)", lambda a: sgl_kernel.bmm_fp8(a["A_fp8"], a["B_fp8"], a["A_scale"], a["B_scale"], torch.bfloat16)))
    for be in ("cublas", "cutlass", "cudnn", "auto"):
        def mk(be):
            def f(a):
                return flashinfer.bmm_fp8(a["A_fp8"], a["B_fp8"], a["A_scale"], a["B_scale"], torch.bfloat16, backend=be)
            return f
        cands.append((f"flashinfer.bmm_fp8 [{be}]", mk(be)))
        # column-major B variant (flashinfer wants B col-major): pass an explicit col-major copy view
        def mk_cm(be):
            def f(a):
                Bcm = a["B_fp8"].transpose(-1, -2).contiguous().transpose(-1, -2)  # col-major (b,k,n)
                return flashinfer.bmm_fp8(a["A_fp8"], Bcm, a["A_scale"], a["B_scale"], torch.bfloat16, backend=be)
            return f
        cands.append((f"flashinfer.bmm_fp8 [{be}] Bcolmajor", mk_cm(be)))

    for name, fn in cands:
        try:
            out = fn(inp)
            d = calc_diff(out, ref)
            ok = d <= 5e-6
            t = span_us(fn, inp)   # measure span whenever it RUNS (span is the falsification signal even if layout->calc_diff is off)
            hbm = ops.cost("absorbed_W_UV","decode",M)[1] / (t*1e-6) / 8e12 * 100
            print(f"  {name:<40} calc_diff={d:.2e} {'OK ' if ok else 'BAD'} span={t:8.4f} us  HBM={hbm:5.1f}%")
        except Exception as e:
            print(f"  {name:<40} ERROR {repr(e)[:90]}")
