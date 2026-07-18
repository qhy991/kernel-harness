"""Exploration harness (NOT the candidate) — rank masked-grouped-GEMM dispatch
strategies for GLM-5.2 moe_down decode by CUPTI device-kernel latency + correctness.

Uses the harness's own glm52_ops (inputs/oracle/compare/cost/reward) and timing
(CUPTI cold-L2 device-kernel median) so numbers are comparable to the gate.
Run:  CUDA_VISIBLE_DEVICES=0 python docs/explore/explore_dispatch.py
"""
from __future__ import annotations
import importlib.util, sys, statistics
from pathlib import Path

HARNESS = Path("/home/qinhaiyan/Kernel-Harness/testbench/harness")

def _load(name):
    spec = importlib.util.spec_from_file_location(f"_x_{name}", HARNESS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec); sys.modules[f"_x_{name}"] = mod
    spec.loader.exec_module(mod); return mod

# keep harness dir OFF sys.path like evaluate_task does
import torch
ops = _load("glm52_ops")
tb_timing = _load("timing")
import deep_gemm

OP, PHASE = "moe_down", "decode"
DEV = torch.device("cuda:0")

def build(M):
    return ops.build_inputs(OP, PHASE, M, ops.DEFAULT_S, DEV, 0)

def ref_out(inputs):
    out = inputs["out"]
    deep_gemm.fp8_m_grouped_gemm_nt_masked(
        (inputs["x_fp8"], inputs["x_scale"]), (inputs["w_fp8"], inputs["w_scale"]),
        out, inputs["masked_m"], inputs["expected_m"])
    return out

# ---- dispatch strategies (each takes inputs, writes+returns out) ----
def strat_reference(inputs):
    out = inputs["out"]
    deep_gemm.fp8_m_grouped_gemm_nt_masked(
        (inputs["x_fp8"], inputs["x_scale"]), (inputs["w_fp8"], inputs["w_scale"]),
        out, inputs["masked_m"], inputs["expected_m"])
    return out

def strat_disable_cast_f32(inputs):
    # pass f32 scales but disable internal ue8m0 cast (uses f32 path directly?)
    out = inputs["out"]
    deep_gemm.fp8_m_grouped_gemm_nt_masked(
        (inputs["x_fp8"], inputs["x_scale"]), (inputs["w_fp8"], inputs["w_scale"]),
        out, inputs["masked_m"], inputs["expected_m"], disable_ue8m0_cast=True)
    return out

def _pack(sf):
    return deep_gemm.get_mn_major_tma_aligned_packed_ue8m0_tensor(sf)

def strat_prepack_ue8m0(inputs):
    out = inputs["out"]
    xs = _pack(inputs["x_scale"])
    ws = _pack(inputs["w_scale"])
    deep_gemm.fp8_m_grouped_gemm_nt_masked(
        (inputs["x_fp8"], xs), (inputs["w_fp8"], ws),
        out, inputs["masked_m"], inputs["expected_m"], disable_ue8m0_cast=True)
    return out

STRATS = {
    "reference(f32,cast)":  strat_reference,
    "f32+disable_cast":     strat_disable_cast_f32,
    "prepack_ue8m0":        strat_prepack_ue8m0,
}

def check(inputs_builder, fn):
    inputs = inputs_builder()
    r = ops.reference(OP, PHASE, inputs)
    r = r.clone() if torch.is_tensor(r) else r
    ops.poison(inputs)
    try:
        c = fn(inputs)
        res = ops.compare(r, c, OP, PHASE, inputs)
        return res["pass"], res.get("calc_diff")
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"

def bench(inputs_builder, fn, M):
    # replicate gate: repeat=5 samples of CUPTI cold-L2 median over 30 iters
    inputs = inputs_builder()
    setup = lambda: {k:(v.clone() if torch.is_tensor(v) else v) for k,v in inputs.items()}
    samples = [tb_timing.time_runnable(fn, setup=setup, warmup=3, rep=30, device=DEV)
               for _ in range(5)]
    return statistics.median(samples), min(samples), max(samples)

def main():
    for M in (16, 32):
        flops, byts, dtype = ops.cost(OP, PHASE, M)
        ceil_us = byts / (0.40 * ops.HBM_BYTES_PER_S) * 1e6
        print(f"\n===== M={M}  bytes={int(byts):,}  40%-ceiling={ceil_us:.3f}us =====")
        builder = lambda M=M: build(M)
        # masked_m distribution
        mm = build(M)["masked_m"].tolist()
        print(f"  masked_m distribution: {mm}  (sum={sum(mm)}, expected_m={build(M)['expected_m']})")
        print(f"  {'strategy':<22} {'ok':>4} {'calc_diff':>11} {'med_us':>9} {'min_us':>9} {'HBM%':>7}")
        for name, fn in STRATS.items():
            ok, diff = check(builder, fn)
            if ok is None:
                print(f"  {name:<22} {'ERR':>4}  {str(diff)[:50]}")
                continue
            med, lo, hi = bench(builder, fn, M)
            bw = byts / (med*1e-3) / ops.HBM_BYTES_PER_S * 100
            ds = f"{diff:.2e}" if isinstance(diff,float) else str(diff)
            print(f"  {name:<22} {str(ok):>4} {ds:>11} {med*1e3:>9.2f} {lo*1e3:>9.2f} {bw:>6.2f}%")

if __name__ == "__main__":
    main()
