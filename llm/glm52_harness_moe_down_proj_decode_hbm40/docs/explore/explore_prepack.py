"""Experiment: does pre-packed-scale + disable_ue8m0_cast=True skip the reference's
per-call transform overhead? Measure correctness + latency split.  (NOT the candidate.)
"""
from __future__ import annotations
import importlib.util, sys, statistics
from pathlib import Path
HARNESS = Path("/home/qinhaiyan/Kernel-Harness/testbench/harness")
def _load(name):
    spec = importlib.util.spec_from_file_location(f"_x_{name}", HARNESS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec); sys.modules[f"_x_{name}"] = mod
    spec.loader.exec_module(mod); return mod
import torch
ops = _load("glm52_ops"); tb = _load("timing")
import deep_gemm
DEV = torch.device("cuda:0")
OP, PHASE = "moe_down", "decode"

def build(M): return ops.build_inputs(OP, PHASE, M, ops.DEFAULT_S, DEV, 0)

def tsr(sf, mn, k, is_sfa, E):
    # transform_sf_into_required_layout for grouped scales
    return deep_gemm.transform_sf_into_required_layout(
        sf, mn=mn, k=k, recipe=(1,128,128), num_groups=E, is_sfa=is_sfa, disable_ue8m0_cast=False)

def pack_mn(sf):
    return deep_gemm.get_mn_major_tma_aligned_packed_ue8m0_tensor(sf)

def bench(fn, inputs, reps=5):
    setup = lambda: {k:(v.clone() if torch.is_tensor(v) else v) for k,v in inputs.items()}
    s = [tb.time_runnable(fn, setup=setup, warmup=3, rep=30, device=DEV) for _ in range(reps)]
    return statistics.median(s)*1e3, min(s)*1e3

def correctness(fn, M):
    inputs = build(M)
    r = ops.reference(OP, PHASE, inputs); r = r.clone()
    ops.poison(inputs)
    c = fn(inputs)
    res = ops.compare(r, c, OP, PHASE, inputs)
    return res["pass"], res.get("calc_diff")

for M in (16, 32):
    inputs = build(M)
    E = inputs["E"]; N = inputs["N"]; K = 2048; em = inputs["expected_m"]
    flops, byts, _ = ops.cost(OP, PHASE, M)
    print(f"\n===== M={M}  bytes={int(byts):,}  40%-ceil={byts/(0.4*ops.HBM_BYTES_PER_S)*1e6:.2f}us =====")

    # inspect transform output shapes/dtypes
    xs_t = tsr(inputs["x_scale"], em, K, True, E)
    ws_t = tsr(inputs["w_scale"], N, K, False, E)
    print(f"  x_scale {tuple(inputs['x_scale'].shape)} f32 -> transform {tuple(xs_t.shape)} {xs_t.dtype}")
    print(f"  w_scale {tuple(inputs['w_scale'].shape)} f32 -> transform {tuple(ws_t.shape)} {ws_t.dtype}")

    def strat_prepacked_transform(inp):
        out = inp["out"]
        xs = tsr(inp["x_scale"], em, K, True, E)
        ws = tsr(inp["w_scale"], N, K, False, E)
        deep_gemm.fp8_m_grouped_gemm_nt_masked((inp["x_fp8"], xs),(inp["w_fp8"], ws),
            out, inp["masked_m"], inp["expected_m"], disable_ue8m0_cast=True)
        return out

    # pre-transform ONCE outside timing (to measure GEMM-only latency with packed scales)
    xs_fixed = tsr(inputs["x_scale"], em, K, True, E).clone()
    ws_fixed = tsr(inputs["w_scale"], N, K, False, E).clone()
    def strat_gemm_only(inp):
        out = inp["out"]
        deep_gemm.fp8_m_grouped_gemm_nt_masked((inp["x_fp8"], xs_fixed),(inp["w_fp8"], ws_fixed),
            out, inp["masked_m"], inp["expected_m"], disable_ue8m0_cast=True)
        return out

    def strat_reference(inp):
        out = inp["out"]
        deep_gemm.fp8_m_grouped_gemm_nt_masked((inp["x_fp8"], inp["x_scale"]),(inp["w_fp8"], inp["w_scale"]),
            out, inp["masked_m"], inp["expected_m"])
        return out

    for name, fn in [("reference", strat_reference),
                     ("prepack_transform(timed)", strat_prepacked_transform),
                     ("gemm_only(scales pre-fixed)", strat_gemm_only)]:
        try:
            ok, diff = correctness(fn, M)
        except Exception as e:
            print(f"  {name:<28} CORRECTNESS ERR: {type(e).__name__}: {e}"); continue
        med, lo = bench(fn, inputs)
        bw = byts/(med*1e-3)/ops.HBM_BYTES_PER_S*100
        ds = f"{diff:.2e}" if isinstance(diff,float) else str(diff)
        print(f"  {name:<28} ok={str(ok):<5} diff={ds:<10} med={med:6.2f}us min={lo:6.2f}us HBM={bw:5.1f}%")
