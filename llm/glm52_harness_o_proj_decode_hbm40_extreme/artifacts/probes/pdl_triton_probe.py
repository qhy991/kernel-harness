"""t6: exhaust the two allowed levers on the SEED (best correct candidate).
 (a) PDL — deep_gemm.set_pdl(True): can programmatic dependent launch shrink the pack->GEMM gap
     in the device-kernel span?  (b) Triton pack control — another separate-kernel approach; show
     it too is bounded by the single-kernel floor. Authoritative cold-L2 device-kernel timer.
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
run = seed.run

DEV = "cuda"; REPEAT, WARMUP, REP = 10, 3, 30
BYTES = {16: 101154816.0, 32: 101621760.0}; CEIL = {16: 31.611, 32: 31.757}; HBM = 8.0e12
def auth_us(fn, setup):
    return statistics.median(tb_timing.time_runnable(fn, setup=setup, warmup=WARMUP, rep=REP, device=DEV)
                             for _ in range(REPEAT)) * 1e3
def hbm(us, M): return BYTES[M] / (us * 1e-6) / HBM
def clone(d): return {k: (v.clone() if torch.is_tensor(v) else v) for k, v in d.items()}

# ---- (a) PDL on/off, seed end2end ----
has_pdl = hasattr(deep_gemm, "set_pdl")
print(f"deep_gemm.set_pdl available: {has_pdl}")
print(f"{'M':>3} {'pdl':>5} {'end2end':>9} {'HBM%':>7} {'ceiling':>8} {'PASS40':>7}")
for M in (16, 32):
    ins = ops.build_inputs("o_proj", "decode", M, 65536, DEV, 0)
    for pdl in (False, True):
        if has_pdl:
            try: deep_gemm.set_pdl(pdl)
            except Exception as e: print("  set_pdl err", e)
        e2e = auth_us(lambda a: run(a), lambda: clone(ins))
        print(f"{M:>3} {str(pdl):>5} {e2e:>9.3f} {hbm(e2e,M)*100:>6.2f}% {CEIL[M]:>8.3f} {str(e2e<=CEIL[M]):>7}")
if has_pdl:
    try: deep_gemm.set_pdl(False)
    except Exception: pass

# ---- (b) Triton pack control: another separate-kernel pack; measure pack_only ----
try:
    import triton, triton.language as tl
    @triton.jit
    def _tri_pack_w(ws_ptr, wbuf_ptr, Nblk, KP, ws_sr, ws_sk, BLOCK: tl.constexpr):
        pid = tl.program_id(0)   # one program per (src,kp) tile
        src = pid // KP; kp = pid % KP
        acc = tl.zeros((), dtype=tl.int32)
        for j in range(4):
            f = tl.load(ws_ptr + src * ws_sr + (4 * kp + j) * ws_sk)
            bits = f.to(tl.int32, bitcast=True)
            acc = acc | (((bits >> 23) & 0xFF) << (8 * j))
        offs = kp * (Nblk * 128) + src * 128 + tl.arange(0, BLOCK)
        tl.store(wbuf_ptr + offs, tl.full((BLOCK,), 0, tl.int32) + acc)
    def tri_pack(x_scale, w_scale):
        Nblk = w_scale.shape[0]; KP = x_scale.shape[1] // 4; N = Nblk * 128
        wbuf = torch.empty(KP * N, dtype=torch.int32, device=DEV)
        _tri_pack_w[(Nblk * KP,)](w_scale, wbuf, Nblk, KP,
                                  w_scale.stride(0), w_scale.stride(1), BLOCK=128)
        return wbuf
    ins16 = ops.build_inputs("o_proj", "decode", 16, 65536, DEV, 0)
    _ = tri_pack(ins16["x_scale"], ins16["w_scale"])  # warm/compile
    torch.cuda.synchronize()
    tri_only = auth_us(lambda a: tri_pack(a[0], a[1]),
                       lambda: [ins16["x_scale"].clone(), ins16["w_scale"].clone()])
    print(f"\nTriton weight-pack control pack_only = {tri_only:.3f} us "
          f"(vs seed CUDA pack ~2.7us, noop floor ~2.07us)")
except Exception as e:
    print(f"\nTriton control skipped: {type(e).__name__}: {e}")
