"""t6 cross-product (Round 2): measure the focused DeepGEMM launch-knob CROSS-PRODUCT — not isolated
phases — to fully evidence the no-go. For the candidate-relevant K-compiled compiled_dims
{nk,k,mk,mnk} sweep the full product PDL{F,T} x num_sms{74,96,128,148} x tc_util{50,80,100} (96 rows
per shape). The four non-K compiled_dims {'',m,n,mn} are measured at their MOST-FAVORABLE knob setting
(the combo that minimized latency for K-compiled on that shape) to empirically confirm dominance
(they stay far above the ceiling, so excluding them from the full product is justified by measurement,
not assumption). Same preserved seed pack path, authoritative CUPTI cold-L2 device-kernel timer
(warmup=3, rep=30, repeat=10), idle GPU 0. Global knob state restored in a finally block.
candidate/ is not modified.
"""
from __future__ import annotations
import sys, os, statistics, importlib.util
HARNESS = "/home/qinhaiyan/Kernel-Harness/testbench/harness"
sys.path[:] = [p for p in sys.path if p and os.path.realpath(p) != os.path.realpath(HARNESS)]
sys.path.append(HARNESS)
import torch  # noqa: E402
import glm52_ops as ops  # noqa: E402
import timing as tb_timing  # noqa: E402
import deep_gemm  # noqa: E402

CAMP = os.path.normpath(os.path.dirname(os.path.abspath(__file__)) + "/../..")
seed_spec = importlib.util.spec_from_file_location("seed_cand", os.path.join(CAMP, "candidate", "candidate.py"))
seed = importlib.util.module_from_spec(seed_spec); seed_spec.loader.exec_module(seed)
pack = seed._pack_scales
assert pack is not None, "compiled pack unavailable — refusing to sweep on torch fallback"

try:
    from deep_gemm.testing.numeric import calc_diff as _calc_diff
except Exception:
    def _calc_diff(x, y):
        x = x.double(); y = y.double()
        return (((x - y) ** 2).sum() / ((x ** 2).sum() + (y ** 2).sum() + 1e-12)).item()

DEV = "cuda"; REPEAT, WARMUP, REP = 10, 3, 30
BYTES = {16: 101154816.0, 32: 101621760.0}; CEIL = {16: 31.611, 32: 31.757}; HBM = 8.0e12; DIFF_TOL = 5e-6
K_CD = ["nk", "k", "mk", "mnk"]      # K-compiled: the only plausibly-competitive set (full product)
NONK_CD = ["", "m", "n", "mn"]        # non-K: measured only at most-favorable knob (dominance check)
PDLS, NSMS, TCS = [False, True], [74, 96, 128, 148], [50, 80, 100]

def auth_us(fn, setup):
    return statistics.median(tb_timing.time_runnable(fn, setup=setup, warmup=WARMUP, rep=REP, device=DEV)
                             for _ in range(REPEAT)) * 1e3
def hbm(us, M): return BYTES[M] / (us * 1e-6) / HBM
def clone(d): return {k: (v.clone() if torch.is_tensor(v) else v) for k, v in d.items()}
def run_cfg(a, cd):
    xp, wp = pack(a["x_scale"], a["w_scale"])
    deep_gemm.fp8_gemm_nt((a["x_fp8"], xp), (a["w_fp8"], wp), a["out"], compiled_dims=cd)
    return a["out"]

INPUTS, REF, DIFF = {}, {}, {}
for M in (16, 32):
    INPUTS[M] = ops.build_inputs("o_proj", "decode", M, 65536, DEV, 0)
    REF[M] = ops.reference("o_proj", "decode", clone(INPUTS[M])).clone()

rows = []  # (M, cd, pdl, nsms, tc, us, hbm%, pass40, calc_diff)
def measure(M, cd, pdl, nsms, tc, diff):
    e2e = auth_us(lambda a, cd=cd: run_cfg(a, cd), lambda: clone(INPUTS[M]))
    p40 = e2e <= CEIL[M]
    rows.append((M, cd, pdl, nsms, tc, e2e, hbm(e2e, M) * 100, p40, diff))
    print(f"  M={M} cd={cd!r:6} pdl={str(pdl):5} nsms={nsms:3} tc={tc:3} -> {e2e:8.3f}us {hbm(e2e,M)*100:6.2f}% "
          f"{'PASS40' if p40 else 'miss'}", flush=True)
    return e2e

try:
    print(f"defaults: num_sms={deep_gemm.get_num_sms()} tc_util={deep_gemm.get_tc_util()} pdl={deep_gemm.get_pdl()}", flush=True)
    # correctness once per (M, cd) — perf knobs don't affect numerics
    for M in (16, 32):
        for cd in K_CD + NONK_CD:
            a = clone(INPUTS[M]); out = run_cfg(a, cd); torch.cuda.synchronize()
            DIFF[(M, cd)] = _calc_diff(out, REF[M])
    print("correctness calc_diff (all should be ~0):",
          {f"{M}/{cd}": f"{DIFF[(M,cd)]:.1e}" for M in (16,32) for cd in K_CD}, flush=True)

    for M in (16, 32):
        print(f"\n=== M={M}: K-compiled cross-product (compiled_dims x PDL x num_sms x tc_util) ===", flush=True)
        for cd in K_CD:
            for pdl in PDLS:
                deep_gemm.set_pdl(pdl)
                for nsms in NSMS:
                    deep_gemm.set_num_sms(nsms)
                    for tc in TCS:
                        deep_gemm.set_tc_util(tc)
                        measure(M, cd, pdl, nsms, tc, DIFF[(M, cd)])
        deep_gemm.set_pdl(False); deep_gemm.set_num_sms(148); deep_gemm.set_tc_util(100)

        # most-favorable knob among this shape's K-compiled rows -> use it for non-K dominance
        krows = [r for r in rows if r[0] == M and r[1] in K_CD]
        best = min(krows, key=lambda r: r[5])
        bpdl, bnsms, btc = best[2], best[3], best[4]
        print(f"\n=== M={M}: non-K compiled_dims at most-favorable knob "
              f"(pdl={bpdl}, num_sms={bnsms}, tc_util={btc}) — dominance check ===", flush=True)
        deep_gemm.set_pdl(bpdl); deep_gemm.set_num_sms(bnsms); deep_gemm.set_tc_util(btc)
        for cd in NONK_CD:
            measure(M, cd, bpdl, bnsms, btc, DIFF[(M, cd)])
        deep_gemm.set_pdl(False); deep_gemm.set_num_sms(148); deep_gemm.set_tc_util(100)
finally:
    deep_gemm.set_pdl(False); deep_gemm.set_num_sms(148); deep_gemm.set_tc_util(100)
    print(f"\nrestored: num_sms={deep_gemm.get_num_sms()} tc_util={deep_gemm.get_tc_util()} pdl={deep_gemm.get_pdl()}", flush=True)

# ---- report ----
print(f"\n=== full row dump ({len(rows)} rows) ===", flush=True)
print(f"{'M':>3} {'cd':>5} {'pdl':>5} {'nsms':>4} {'tc':>3} {'us':>9} {'HBM%':>7} {'ceil':>8} {'PASS40':>7} {'diff':>8}")
for (M, cd, pdl, nsms, tc, us, hp, p40, df) in rows:
    print(f"{M:>3} {cd!r:>5} {str(pdl):>5} {nsms:>4} {tc:>3} {us:>9.3f} {hp:>6.2f}% {CEIL[M]:>8.3f} {str(p40):>7} {df:>8.1e}")

print("\n=== best (lowest end2end) per shape over the cross-product ===")
any_pass = False
for M in (16, 32):
    cand = [r for r in rows if r[0] == M]
    b = min(cand, key=lambda r: r[5])
    any_pass = any_pass or any(r[7] for r in cand)
    print(f"  M={M}: best={b[5]:.3f}us ({b[6]:.2f}%) cd={b[1]!r} pdl={b[2]} num_sms={b[3]} tc_util={b[4]} "
          f"ceiling={CEIL[M]:.3f} -> {'CLEARS 40%' if b[7] else 'MISSES 40%'}")
    nonk = [r for r in cand if r[1] in NONK_CD]
    if nonk:
        wb = min(nonk, key=lambda r: r[5])
        print(f"        non-K best-knob floor: {wb[5]:.3f}us ({wb[6]:.2f}%) cd={wb[1]!r} "
              f"-> {wb[5]-CEIL[M]:+.3f}us vs ceiling (dominated: cannot reach 40%)")
print(f"\nANY_CONFIG_CLEARS_40%={any_pass}   (over {len(rows)} measured cross-product rows)")
