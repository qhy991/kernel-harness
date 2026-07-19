"""t6 completion: sweep ALL DeepGEMM public launch knobs on the PRESERVED seed path (pack every
call via the seed's compiled extension, then deep_gemm.fp8_gemm_nt with the knob under test).
Knobs: compiled_dims (guarded enumeration + correctness), set_num_sms, set_tc_util, set_pdl.
Authoritative CUPTI cold-L2 device-kernel median, warmup=3 x rep=30 x repeat=10, idle GPU 0.
Global knob state is restored after every block. Candidate/ is not modified.
"""
from __future__ import annotations
import sys, os, statistics, importlib.util, traceback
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
BYTES = {16: 101154816.0, 32: 101621760.0}; CEIL = {16: 31.611, 32: 31.757}; HBM = 8.0e12
DIFF_TOL = 5e-6
def auth_us(fn, setup):
    return statistics.median(tb_timing.time_runnable(fn, setup=setup, warmup=WARMUP, rep=REP, device=DEV)
                             for _ in range(REPEAT)) * 1e3
def hbm(us, M): return BYTES[M] / (us * 1e-6) / HBM
def clone(d): return {k: (v.clone() if torch.is_tensor(v) else v) for k, v in d.items()}

def run_cfg(a, cd):
    xp, wp = pack(a["x_scale"], a["w_scale"])
    deep_gemm.fp8_gemm_nt((a["x_fp8"], xp), (a["w_fp8"], wp), a["out"], compiled_dims=cd)
    return a["out"]

INPUTS, REF = {}, {}
for M in (16, 32):
    INPUTS[M] = ops.build_inputs("o_proj", "decode", M, 65536, DEV, 0)
    REF[M] = ops.reference("o_proj", "decode", clone(INPUTS[M])).clone()

def correctness(M, cd):
    try:
        a = clone(INPUTS[M]); out = run_cfg(a, cd); torch.cuda.synchronize()
        return _calc_diff(out, REF[M]), None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"

rows = []  # (M, cd, pdl, num_sms, tc_util, us, hbm%, pass40, calc_diff, note)
def measure(M, cd, pdl, nsms, tc, note=""):
    try:
        e2e = auth_us(lambda a, cd=cd: run_cfg(a, cd), lambda: clone(INPUTS[M]))
        rows.append((M, cd, pdl, nsms, tc, e2e, hbm(e2e, M) * 100, e2e <= CEIL[M], None, note))
    except Exception as e:
        rows.append((M, cd, pdl, nsms, tc, None, None, False, None, f"MEASURE_ERR {type(e).__name__}: {e}"))

print(f"defaults: num_sms={deep_gemm.get_num_sms()} tc_util={deep_gemm.get_tc_util()} pdl={deep_gemm.get_pdl()}")

# ---------------- Phase A: compiled_dims (correctness-gated) x PDL ----------------
CD_VALUES = ["", "m", "n", "k", "mn", "nk", "mk", "mnk"]
print("\n=== Phase A: compiled_dims sweep (num_sms=148, tc_util=100) ===")
cd_supported = {}
for M in (16, 32):
    for cd in CD_VALUES:
        diff, err = correctness(M, cd)
        supported = err is None and diff is not None and diff <= DIFF_TOL
        cd_supported[(M, cd)] = supported
        tag = f"diff={diff:.2e}" if diff is not None else f"UNSUPPORTED {err}"
        print(f"  M={M} cd={cd!r:6} correctness: {tag} -> {'ok' if supported else 'reject'}")
        if err is not None:
            rows.append((M, cd, None, 148, 100, None, None, False, None, f"UNSUPPORTED {err}"))
            continue
        for pdl in (False, True):
            deep_gemm.set_pdl(pdl)
            measure(M, cd, pdl, 148, 100, note=("incorrect" if not supported else ""))
        deep_gemm.set_pdl(False)

# ---------------- Phase B: num_sms x PDL (cd=nk) ----------------
print("\n=== Phase B: set_num_sms sweep (cd='nk', tc_util=100) ===")
for M in (16, 32):
    for nsms in (74, 96, 128, 148):
        try: deep_gemm.set_num_sms(nsms)
        except Exception as e:
            rows.append((M, "nk", None, nsms, 100, None, None, False, None, f"set_num_sms rejected {type(e).__name__}: {e}")); continue
        for pdl in (False, True):
            deep_gemm.set_pdl(pdl); measure(M, "nk", pdl, nsms, 100)
        deep_gemm.set_pdl(False)
    deep_gemm.set_num_sms(148)  # restore
deep_gemm.set_num_sms(148)

# ---------------- Phase C: tc_util x PDL (cd=nk, num_sms=148) ----------------
print("\n=== Phase C: set_tc_util sweep (cd='nk', num_sms=148) ===")
for M in (16, 32):
    for tc in (50, 80, 100):
        try: deep_gemm.set_tc_util(tc)
        except Exception as e:
            rows.append((M, "nk", None, 148, tc, None, None, False, None, f"set_tc_util rejected {type(e).__name__}: {e}")); continue
        for pdl in (False, True):
            deep_gemm.set_pdl(pdl); measure(M, "nk", pdl, 148, tc)
        deep_gemm.set_pdl(False)
    deep_gemm.set_tc_util(100)  # restore
deep_gemm.set_tc_util(100); deep_gemm.set_pdl(False)

# ---------------- report ----------------
print(f"\n{'M':>3} {'cd':>4} {'pdl':>5} {'nsms':>4} {'tc':>3} {'us':>9} {'HBM%':>7} {'ceil':>8} {'PASS40':>7} {'note':>24}")
for (M, cd, pdl, nsms, tc, us, hp, p40, cdf, note) in rows:
    uss = f"{us:.3f}" if us is not None else "-"
    hps = f"{hp:.2f}%" if hp is not None else "-"
    print(f"{M:>3} {cd!r:>4} {str(pdl):>5} {nsms:>4} {tc:>3} {uss:>9} {hps:>7} {CEIL[M]:>8.3f} {str(p40):>7} {note[:24]:>24}")

ok = [r for r in rows if r[5] is not None]
print("\n=== best (lowest end2end) per shape, among measured configs ===")
for M in (16, 32):
    cand = [r for r in ok if r[0] == M]
    if not cand: print(f"  M={M}: no measured config"); continue
    b = min(cand, key=lambda r: r[5])
    print(f"  M={M}: best={b[5]:.3f} us ({b[6]:.2f}%) cd={b[1]!r} pdl={b[2]} num_sms={b[3]} tc_util={b[4]} "
          f"ceiling={CEIL[M]:.3f} -> {'CLEARS 40%' if b[7] else 'MISSES 40%'}")
any_pass = any(r[7] for r in ok)
print(f"\nANY_CONFIG_CLEARS_40%={any_pass}")
