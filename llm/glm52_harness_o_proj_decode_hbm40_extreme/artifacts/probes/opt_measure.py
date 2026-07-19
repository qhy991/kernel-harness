"""t5 experiment: build the optimized pack, prove byte-identical output vs the seed, measure the
TRUE single-kernel floor (hand-written noop), the optimized pack_only, and optimized end2end —
plus a grid-config sweep and a PDL trial. All via the harness's own cold-L2 device-kernel timer.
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
from torch.utils.cpp_extension import load as load_ext  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CAMP = os.path.normpath(HERE + "/../..")
SEED_DIR = os.path.join(CAMP, "candidate")
OPT_DIR = os.path.join(CAMP, "variants", "opt_pack")

# seed pack (reference for byte-identity)
seed_spec = importlib.util.spec_from_file_location("seed_cand", os.path.join(SEED_DIR, "candidate.py"))
seed = importlib.util.module_from_spec(seed_spec); seed_spec.loader.exec_module(seed)
seed_pack = seed._pack_scales

# optimized ext (unique name so it doesn't collide with the seed's compiled ext)
opt = load_ext(name="glm52_oproj_decode_scale_pack_opt",
               sources=[os.path.join(OPT_DIR, "scale_pack.cu")], verbose=False)

DEV = "cuda"; REPEAT, WARMUP, REP = 10, 3, 30
BYTES = {16: 101154816.0, 32: 101621760.0}; CEIL = {16: 31.611, 32: 31.757}; HBM = 8.0e12
def auth_us(fn, setup):
    return statistics.median(tb_timing.time_runnable(fn, setup=setup, warmup=WARMUP, rep=REP, device=DEV)
                             for _ in range(REPEAT)) * 1e3
def hbm(us, M): return BYTES[M] / (us * 1e-6) / HBM

# ---- byte-identity check on both shapes (fresh random-ish inputs from build_inputs) ----
print("=== byte-identity: optimized pack vs seed pack ===")
ok_all = True
for M in (16, 32):
    ins = ops.build_inputs("o_proj", "decode", M, 65536, DEV, 0)
    xs, ws = ins["x_scale"], ins["w_scale"]
    xps, wps = seed_pack(xs, ws)
    xpo, wpo = opt.pack_scales(xs, ws)
    xe = torch.equal(xps.contiguous().view(torch.int32), xpo.contiguous().view(torch.int32))
    we = torch.equal(wps.contiguous().view(torch.int32), wpo.contiguous().view(torch.int32))
    ok_all &= xe and we
    print(f"  M={M}: x_packed identical={xe}  w_packed identical={we}  shapes x{tuple(xpo.shape)} w{tuple(wpo.shape)}")
print(f"BYTE_IDENTICAL_ALL={ok_all}")
assert ok_all, "optimized pack is NOT byte-identical to the seed — losslessness violated"

# ---- true single-kernel floor (hand-written noop) ----
scratch = torch.empty(32, dtype=torch.int32, device=DEV)
noop = auth_us(lambda a: opt.noop_launch(a), lambda: scratch)
print(f"\n=== true single-kernel floor (hand-written noop) = {noop:.3f} us ===")

# ---- optimized pack_only + end2end, per shape; grid sweep ----
def run_opt(a, blocks, threads):
    xp, wp = opt.pack_scales_cfg(a["x_scale"], a["w_scale"], blocks, threads)
    deep_gemm.fp8_gemm_nt((a["x_fp8"], xp), (a["w_fp8"], wp), a["out"], compiled_dims="nk")
    return a["out"]

print(f"\n{'M':>3} {'cfg(blk,thr)':>14} {'pack_only':>10} {'end2end':>9} {'e2e_HBM%':>9} {'ceiling':>8} {'PASS40':>7}")
best = {}
for M in (16, 32):
    ins = ops.build_inputs("o_proj", "decode", M, 65536, DEV, 0)
    for (b, t) in [(148, 256), (296, 128), (592, 64), (1536, 32), (74, 512)]:
        po = auth_us(lambda a, b=b, t=t: opt.pack_scales_cfg(a[0], a[1], b, t),
                     lambda: [ins["x_scale"].clone(), ins["w_scale"].clone()])
        e2e = auth_us(lambda a, b=b, t=t: run_opt(a, b, t),
                      lambda: {k: (v.clone() if torch.is_tensor(v) else v) for k, v in ins.items()})
        hp = hbm(e2e, M) * 100
        pass40 = e2e <= CEIL[M]
        print(f"{M:>3} {f'({b},{t})':>14} {po:>10.3f} {e2e:>9.3f} {hp:>8.2f}% {CEIL[M]:>8.3f} {str(pass40):>7}")
        if M not in best or e2e < best[M][0]:
            best[M] = (e2e, b, t, po)

print("\n=== best optimized end2end per shape ===")
for M in (16, 32):
    e2e, b, t, po = best[M]
    print(f"  M={M}: best end2end={e2e:.3f} us ({hbm(e2e,M)*100:.2f}%) cfg=({b},{t}) pack_only={po:.3f} "
          f"ceiling={CEIL[M]:.3f} -> {'CLEARS 40%' if e2e<=CEIL[M] else 'MISSES 40%'}")
