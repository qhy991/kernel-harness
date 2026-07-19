"""Floor probe (AC-2 evidence) — decompose the candidate's authoritative device-kernel
span into GEMM floor, pack-only, and residual (pack + pack->GEMM gap), using the harness's
OWN CUPTI cold-L2 device-kernel-median timer and the authoritative repeat=10 x rep=30 x
warmup=3 protocol. Nothing here mutates the harness tree; it only imports its modules.

Definitions (all device-kernel median, us):
  end2end      : run(inputs) as the harness times it (pack + gap + GEMM) — should match the gate.
  gemm_floor   : deep_gemm.fp8_gemm_nt with scales pre-packed OUTSIDE the timed region.
                 The hard lower bound: no pack, no pack->GEMM gap. NOT an accepted candidate.
  pack_only    : just the fused pack kernel.
  residual     : end2end - gemm_floor = the entire removable budget in the device-kernel metric.
A shape is reachable only if gemm_floor <= ceiling AND residual >= (end2end - ceiling).
"""
from __future__ import annotations
import sys, os, statistics, importlib.util

HARNESS = "/home/qinhaiyan/Kernel-Harness/testbench/harness"
# Mirror evaluate_task's shadow guard: keep harness dir importable but not as sys.path[0].
sys.path[:] = [p for p in sys.path if p and os.path.realpath(p) != os.path.realpath(HARNESS)]
sys.path.append(HARNESS)

import torch  # noqa: E402
import glm52_ops as ops  # noqa: E402
import timing as tb_timing  # noqa: E402
import deep_gemm  # noqa: E402

CAND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/../candidate"
CAND_DIR = os.path.normpath(CAND_DIR)
spec = importlib.util.spec_from_file_location("campaign_candidate", os.path.join(CAND_DIR, "candidate.py"))
cand = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cand)
run = cand.run
pack = cand._pack_scales
assert pack is not None, "compiled pack extension not available — refusing to probe on the torch fallback"

def clone_inputs(d):
    return {k: (v.clone() if torch.is_tensor(v) else v) for k, v in d.items()}

S, SEED, DEV = 65536, 0, "cuda"
BYTES = {16: 101154816.0, 32: 101621760.0}
CEIL = {16: 31.611, 32: 31.757}
REPEAT, WARMUP, REP = 10, 3, 30
HBM = 8.0e12

def auth_us(fn, setup):
    """Median (over REPEAT) of the device-kernel median (over REP), in microseconds."""
    meds = [tb_timing.time_runnable(fn, setup=setup, warmup=WARMUP, rep=REP, device=DEV)
            for _ in range(REPEAT)]
    return statistics.median(meds) * 1e3  # ms -> us

def hbm(us, M):
    return BYTES[M] / (us * 1e-6) / HBM

print(f"CUPTI available: {tb_timing._HAVE_CUPTI}")
# NOTE: 'resid>=need?' below is an OPTIMISTIC upper-bound check — it asks only whether the current
# residual (pack+gap) is at least the gap-to-ceiling, i.e. whether removing ALL pack overhead COULD
# reach 40%. It is NOT the disposition: the pack cannot be driven below the ~2 us single-kernel floor
# (see kernel_floor_probe.py), so the real, evidence-backed result is NO-GO. See docs/no_go_disposition.md.
print(f"{'M':>3} {'end2end':>9} {'gemm_floor':>11} {'pack_only':>10} {'residual':>9} "
      f"{'e2e_HBM%':>9} {'floor_HBM%':>10} {'ceil_us':>8} {'floor<=ceil':>11} {'resid>=need?*':>13}")
rows = []
for M in (16, 32):
    inputs = ops.build_inputs("o_proj", "decode", M, S, DEV, SEED)
    x_fp8, w_fp8 = inputs["x_fp8"], inputs["w_fp8"]

    # end-to-end, exactly as the harness times it
    e2e = auth_us(lambda a: run(a), lambda: clone_inputs(inputs))

    # GEMM floor: pre-pack once, time only the GEMM (clone the small consumed tensors per iter)
    xsp, wsp = pack(inputs["x_scale"], inputs["w_scale"])
    out0 = inputs["out"]
    def gemm_fn(a):
        deep_gemm.fp8_gemm_nt((x_fp8, a[0]), (w_fp8, a[1]), a[2], compiled_dims="nk")
    gfloor = auth_us(gemm_fn, lambda: [xsp.clone(), wsp.clone(), out0.clone()])

    # pack only
    ponly = auth_us(lambda a: pack(a[0], a[1]),
                    lambda: [inputs["x_scale"].clone(), inputs["w_scale"].clone()])

    resid = e2e - gfloor
    resid_ge_need = (gfloor <= CEIL[M]) and (resid >= (e2e - CEIL[M]) - 1e-9)
    rows.append((M, e2e, gfloor, ponly, resid))
    print(f"{M:>3} {e2e:>9.3f} {gfloor:>11.3f} {ponly:>10.3f} {resid:>9.3f} "
          f"{hbm(e2e,M)*100:>8.2f}% {hbm(gfloor,M)*100:>9.2f}% {CEIL[M]:>8.3f} "
          f"{str(gfloor<=CEIL[M]):>11} {str(resid_ge_need):>13}")

print()
print("* OPTIMISTIC only. The pack's incremental cost cannot reach 0: any legal separate pack kernel")
print("  floors at ~2.07 us (kernel_floor_probe.py), above the 0.573-0.891 us budget. Disposition: NO-GO.")
print("Interpretation (optimistic upper bound, superseded by the single-kernel floor):")
for (M, e2e, gfloor, ponly, resid) in rows:
    need = e2e - CEIL[M]
    print(f"  M={M}: to reach 40% must remove {need:.3f} us from device-kernel span; "
          f"removable budget (residual pack+gap) = {resid:.3f} us "
          f"-> {'ENOUGH' if resid>=need else 'NOT ENOUGH (GEMM floor too high)'}")
