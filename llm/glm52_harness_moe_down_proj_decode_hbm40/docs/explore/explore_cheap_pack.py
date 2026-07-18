"""Experiment 2: cheap pack via get_mn_major_tma_aligned_packed_ue8m0_tensor
(+ weight-scale row expansion) to hit the required disable_ue8m0_cast=True layout.
Goal: pack + GEMM < 32us, correct.  (NOT the candidate.)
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
PACK = deep_gemm.get_mn_major_tma_aligned_packed_ue8m0_tensor

def build(M): return ops.build_inputs(OP, PHASE, M, ops.DEFAULT_S, DEV, 0)

def bench(fn, inputs, reps=7):
    setup = lambda: {k:(v.clone() if torch.is_tensor(v) else v) for k,v in inputs.items()}
    s = [tb.time_runnable(fn, setup=setup, warmup=3, rep=30, device=DEV) for _ in range(reps)]
    return statistics.median(s)*1e3, min(s)*1e3, max(s)*1e3

def correctness(fn, M):
    inputs = build(M)
    r = ops.reference(OP, PHASE, inputs); r = r.clone()
    ops.poison(inputs)
    c = fn(inputs)
    res = ops.compare(r, c, OP, PHASE, inputs)
    return res["pass"], res.get("calc_diff"), res.get("reason")

for M in (16, 32):
    inputs = build(M)
    byts = ops.cost(OP, PHASE, M)[1]
    ceil = byts/(0.4*ops.HBM_BYTES_PER_S)*1e6
    def hbm(us): return byts/(us*1e-6)/ops.HBM_BYTES_PER_S*100
    print(f"\n===== M={M}  bytes={int(byts):,}  40%-ceil={ceil:.2f}us =====")

    def strat_cheap_pack(inp):
        out = inp["out"]
        xs = PACK(inp["x_scale"])                                   # (E,128,4)
        ws = PACK(inp["w_scale"].repeat_interleave(128, dim=1))     # (E,6144,4)
        deep_gemm.fp8_m_grouped_gemm_nt_masked((inp["x_fp8"], xs),(inp["w_fp8"], ws),
            out, inp["masked_m"], inp["expected_m"], disable_ue8m0_cast=True)
        return out

    # variant: expand via expand() (view, no copy) instead of repeat_interleave
    def strat_cheap_pack_expand(inp):
        out = inp["out"]
        ws3 = inp["w_scale"]  # (E,48,16)
        E, nb, kb = ws3.shape
        ws_exp = ws3.unsqueeze(2).expand(E, nb, 128, kb).reshape(E, nb*128, kb)
        xs = PACK(inp["x_scale"])
        ws = PACK(ws_exp)
        deep_gemm.fp8_m_grouped_gemm_nt_masked((inp["x_fp8"], xs),(inp["w_fp8"], ws),
            out, inp["masked_m"], inp["expected_m"], disable_ue8m0_cast=True)
        return out

    def strat_reference(inp):
        out = inp["out"]
        deep_gemm.fp8_m_grouped_gemm_nt_masked((inp["x_fp8"], inp["x_scale"]),(inp["w_fp8"], inp["w_scale"]),
            out, inp["masked_m"], inp["expected_m"])
        return out

    for name, fn in [("reference", strat_reference),
                     ("cheap_pack(repeat_interleave)", strat_cheap_pack),
                     ("cheap_pack(expand+reshape)", strat_cheap_pack_expand)]:
        try:
            ok, diff, reason = correctness(fn, M)
        except Exception as e:
            print(f"  {name:<32} ERR: {type(e).__name__}: {str(e)[:70]}"); continue
        med, lo, hi = bench(fn, inputs)
        ds = f"{diff:.2e}" if isinstance(diff,float) else str(diff)
        flag = "  <-- UNDER CEIL" if med < ceil else ""
        print(f"  {name:<32} ok={str(ok):<5} diff={ds:<10} med={med:6.2f} min={lo:6.2f} HBM={hbm(med):5.1f}%{flag}")
        if reason: print(f"      reason: {reason[:90]}")
