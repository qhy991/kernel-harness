"""Sweep the identity-1 variants for correctness AND leaf latency in one pass.

A variant is only reported as a speed if it first reproduces the stock
intermediates: bit-exact residual, bit-exact packed scales, and an end-to-end
calc_diff inside tolerance. A faster kernel that is not bit-faithful is not a
candidate, it is a different problem.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import torch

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

from variants import run_variant                                   # noqa: E402
from fused_nq import make_scale_buffers, split_groups              # noqa: E402
from sgl_kernel import fused_add_rmsnorm                           # noqa: E402
from sglang.srt.layers.quantization import fp8_kernel as fk        # noqa: E402
from sglang.jit_kernel.per_token_group_quant_8bit_v2 import (      # noqa: E402
    per_token_group_quant_8bit_v2)
import deep_gemm                                                   # noqa: E402

device = torch.device("cuda:0")
results = {}

for M in (1024, 4096):
    inputs = ops.build_inputs("norm_quant_qkv", "prefill", M, ops.DEFAULT_S, device, 0)
    K, N = inputs["K"], inputs["N"]
    h0, r0 = inputs["_hidden0"], inputs["_residual0"]
    w, eps, gsz = inputs["norm_weight"], inputs["eps"], inputs["group_size"]
    ng0, ng1 = split_groups(K // 128)

    # ── stock reference intermediates + timing ──
    h_ref, r_ref = h0.clone(), r0.clone()
    fused_add_rmsnorm(h_ref, r_ref, w, eps)
    q_ref = torch.empty((M, K), device=device, dtype=torch.float8_e4m3fn)
    sb_ref, sv_ref = make_scale_buffers(M, K, device)
    per_token_group_quant_8bit_v2(h_ref, q_ref, sv_ref, gsz, 1e-10,
                                  fk.fp8_min, fk.fp8_max, scale_ue8m0=True,
                                  fuse_silu_and_mul=False, masked_m=None)
    out_ref = torch.empty(M, N, dtype=torch.bfloat16, device=device)
    deep_gemm.fp8_gemm_nt((q_ref, sv_ref), (inputs["w_fp8"], inputs["w_scale"]), out_ref)
    ref_pair = torch.cat([out_ref.reshape(-1).float(), r_ref.reshape(-1).float()])

    hid, res = inputs["hidden"], inputs["residual"]
    q_c = torch.empty((M, K), device=device, dtype=torch.float8_e4m3fn)
    sb_c, sv_c = make_scale_buffers(M, K, device)
    out_c = torch.empty_like(out_ref)

    t_stock = (tb_timing.time_runnable(
        lambda: fused_add_rmsnorm(hid, res, w, eps), warmup=10, rep=40,
        device=device) * 1e3
        + tb_timing.time_runnable(
        lambda: per_token_group_quant_8bit_v2(hid, q_c, sv_c, gsz, 1e-10,
                                              fk.fp8_min, fk.fp8_max,
                                              scale_ue8m0=True,
                                              fuse_silu_and_mul=False,
                                              masked_m=None),
        warmup=10, rep=40, device=device) * 1e3)
    print(f"\nM={M}  stock pair {t_stock:.3f}us")
    print(f"{'wmode':>5} {'pack':>4} {'nw':>3} {'us':>8} {'leaf x':>7} "
          f"{'resid':>7} {'scale':>7} {'q':>9} {'calc_diff':>11}")

    rows = []
    for wmode in (0, 1, 2):
        for pack in (0, 1):
            for nw in (4, 8):
                hid.copy_(h0); res.copy_(r0)
                try:
                    run_variant(hid, res, w, eps, q_c, sb_c, sv_c, ng0, ng1,
                                wmode=wmode, pack=pack, num_warps=nw)
                    torch.cuda.synchronize()
                except Exception as exc:
                    print(f"{wmode:5d} {pack:4d} {nw:3d}  FAILED "
                          f"{type(exc).__name__}: {str(exc)[:60]}")
                    continue
                deep_gemm.fp8_gemm_nt((q_c, sv_c),
                                      (inputs["w_fp8"], inputs["w_scale"]), out_c)
                torch.cuda.synchronize()
                n = M * K
                res_eq = (res.view(torch.int16) == r_ref.view(torch.int16)).sum().item() / n
                s_eq = (sv_c.contiguous() == sv_ref.contiguous()).sum().item() / sv_c.numel()
                q_eq = (q_c.view(torch.int8) == q_ref.view(torch.int8)).sum().item() / n
                cd = ops.calc_diff(
                    torch.cat([out_c.reshape(-1).float(), res.reshape(-1).float()]),
                    ref_pair)
                ok = (res_eq == 1.0 and s_eq == 1.0 and cd <= ops.DIFF_TOL)

                hid.copy_(h0); res.copy_(r0)
                us = tb_timing.time_runnable(
                    lambda: run_variant(hid, res, w, eps, q_c, sb_c, sv_c, ng0, ng1,
                                        wmode=wmode, pack=pack, num_warps=nw),
                    warmup=10, rep=40, device=device) * 1e3
                print(f"{wmode:5d} {pack:4d} {nw:3d} {us:8.3f} {t_stock/us:7.3f} "
                      f"{100*res_eq:6.2f}% {100*s_eq:6.2f}% {100*q_eq:8.4f}% "
                      f"{cd:11.2e} {'' if ok else '  <-- NOT BIT-FAITHFUL'}")
                rows.append(dict(M=M, wmode=wmode, pack=pack, num_warps=nw,
                                 us=round(us, 3), leaf=round(t_stock / us, 4),
                                 resid_exact=res_eq, scale_exact=s_eq,
                                 q_exact=q_eq, calc_diff=cd, faithful=bool(ok)))
    results[str(M)] = dict(stock_pair_us=t_stock, rows=rows)

Path(HERE / "sweep_variants.json").write_text(json.dumps(results, indent=2))
print(f"\nwrote {HERE/'sweep_variants.json'}")
