"""Is the CUDA-event graph-replay loop carrying a large fixed per-sample cost?

Additive check from the first region run at M=1024:
    nq_stock 22.51 + gemm_only 30.69 = 53.20  vs  stock_ext 45.09
    => ~8.11 us counted twice, i.e. a fixed per-sample term.
And 45.09 - 8.11 = 36.98 us, which is the plan's independently measured 36.96 us
stock region at M=1024. If that term is real it inflates BOTH arms and deflates
every ratio, so the gate would be judged on a number that is not device time.

Two independent measurements of the same quantity:
  1. a trivial single-kernel graph, timed by the identical event loop
  2. CUPTI device-kernel span (the harness's own metric, which excludes launch
     overhead) applied to a graph replay
"""
from __future__ import annotations

import importlib.util
import statistics
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import graph_ab as gab  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod   # dataclasses in timing.py need this
    spec.loader.exec_module(mod)
    return mod


ops = _load("_glm52_ops", REPO / "testbench/harness/glm52_ops.py")
tb_timing = _load("_tb_timing", REPO / "testbench/harness/timing.py")

from sgl_kernel import fused_add_rmsnorm  # noqa: E402
from sglang.srt.layers.quantization import fp8_kernel as fk  # noqa: E402
from sglang.jit_kernel.per_token_group_quant_8bit_v2 import (  # noqa: E402
    per_token_group_quant_8bit_v2)
from fused_nq import fused_add_rmsnorm_quant, make_scale_buffers  # noqa: E402
import deep_gemm  # noqa: E402

M = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
device = torch.device("cuda:0")
flush = gab.L2Flusher(device)

inputs = ops.build_inputs("norm_quant_qkv", "prefill", M, ops.DEFAULT_S, device, 0)
K = inputs["K"]
hidden, residual, w = inputs["hidden"], inputs["residual"], inputs["norm_weight"]
eps, gsz, out = inputs["eps"], inputs["group_size"], inputs["out"]
w_fp8, w_scale = inputs["w_fp8"], inputs["w_scale"]
x_fp8 = torch.empty((M, K), device=device, dtype=torch.float8_e4m3fn)
s_base, s_view = make_scale_buffers(M, K, device)
tiny_a = torch.zeros(1, device=device)
torch.cuda.synchronize()


def trivial():
    tiny_a.add_(1.0)


def stock_ext():
    fused_add_rmsnorm(hidden, residual, w, eps)
    per_token_group_quant_8bit_v2(hidden, x_fp8, s_view, gsz, 1e-10,
                                  fk.fp8_min, fk.fp8_max, scale_ue8m0=True,
                                  fuse_silu_and_mul=False, masked_m=None)
    deep_gemm.fp8_gemm_nt((x_fp8, s_view), (w_fp8, w_scale), out)


def cand():
    fused_add_rmsnorm_quant(hidden, residual, w, eps, x_fp8, s_base, s_view)
    deep_gemm.fp8_gemm_nt((x_fp8, s_view), (w_fp8, w_scale), out)


def gemm_only():
    deep_gemm.fp8_gemm_nt((x_fp8, s_view), (w_fp8, w_scale), out)


arms = {"trivial": trivial, "stock_ext": stock_ext, "cand": cand,
        "gemm_only": gemm_only}
graphs = {k: gab.capture(v) for k, v in arms.items()}
torch.cuda.synchronize()

print(f"M={M}\n{'arm':12s} {'event_us':>10s} {'cupti_us':>10s} {'delta':>8s}")
ev, cu = {}, {}
for name, g in graphs.items():
    ts = []
    for _ in range(40):
        ts.append(gab._time_replay(g, flush, 1) * 1e3)
    ev[name] = statistics.median(ts)
    # CUPTI device-kernel span of the same graph replay
    try:
        cu[name] = tb_timing.time_runnable(lambda: g.replay(), warmup=10, rep=60,
                                           device=device) * 1e3
    except Exception as exc:
        cu[name] = float("nan")
        print(f"  cupti failed for {name}: {type(exc).__name__}: {exc}")
    print(f"{name:12s} {ev[name]:10.3f} {cu[name]:10.3f} "
          f"{ev[name]-cu[name]:8.3f}")

print(f"\nevent-loop fixed overhead (trivial graph): {ev['trivial']:.3f} us")
print(f"additivity check (event): nq-ish  stock_ext - gemm_only = "
      f"{ev['stock_ext']-ev['gemm_only']:.3f} us")
print(f"additivity check (cupti): stock_ext - gemm_only = "
      f"{cu['stock_ext']-cu['gemm_only']:.3f} us")
print(f"\nregion speedup   event-based: {ev['stock_ext']/ev['cand']:.4f}")
print(f"region speedup   cupti-based: {cu['stock_ext']/cu['cand']:.4f}")
print(f"region speedup   event minus trivial: "
      f"{(ev['stock_ext']-ev['trivial'])/(ev['cand']-ev['trivial']):.4f}")
