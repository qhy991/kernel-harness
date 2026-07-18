"""Measure GEMM floor + speed variants (pre-packed scales, repack not timed)."""
import importlib.util, sys, statistics
from pathlib import Path
import torch, triton, triton.language as tl
H = Path("/home/qinhaiyan/Kernel-Harness/testbench/harness")
def load(n):
    s = importlib.util.spec_from_file_location(f"_p_{n}", H / f"{n}.py"); m = importlib.util.module_from_spec(s); sys.modules[s.name] = m; s.loader.exec_module(m); return m
sys.path[:] = [p for p in sys.path if p and Path(p).resolve() != H]
ops = load("glm52_ops"); timing = load("timing")
import deep_gemm as dg
from deep_gemm import get_mn_major_tma_aligned_packed_ue8m0_tensor as packt
dev = torch.device("cuda:0")
def clone(d): return {k: (v.clone() if torch.is_tensor(v) else v) for k, v in d.items()}
bench = timing.bench_gpu_time_with_cupti if timing._HAVE_CUPTI else timing.bench_time_with_cuda_events
def med(fn, setup, rep=60): return statistics.median(bench(fn, warmup=10, rep=rep, setup=setup, device=dev)) * 1e3
def pw(w, N): return packt(w.index_select(-2, torch.arange(N, device=dev) // 128))


@triton.jit
def _noop(p):
    tl.store(p + tl.program_id(0), tl.program_id(0))


for M in (16, 32):
    ins = ops.build_inputs("o_proj", "decode", M, ops.DEFAULT_S, dev, 0)
    N = ins["w_fp8"].shape[0]
    byts = ops.cost("o_proj", "decode", M, ops.DEFAULT_S)[1]
    def hbm(us): return byts / (us * 1e-6) / 8e12
    xp0 = packt(ins["x_scale"]).clone(); wp0 = pw(ins["w_scale"], N).clone()
    scratch = torch.zeros(4, dtype=torch.int32, device=dev)
    base = dict(ins); base["xp"] = xp0; base["wp"] = wp0
    print(f"\n########## M={M}  target<={byts/(0.35*8e12)*1e6:.2f}us ##########")

    def mk(**kw):
        def f(a): i = a[0]; dg.fp8_gemm_nt((i["x_fp8"], i["xp"]), (i["w_fp8"], i["wp"]), i["out"], **kw); return i["out"]
        return f
    print("== GEMM variants (pre-packed scales, repack NOT timed) ==")
    for name, kw in [("default", {}), ("cast=True", dict(disable_ue8m0_cast=True)),
                     ("cdims=nk", dict(compiled_dims='nk')), ("cdims=n", dict(compiled_dims='n')),
                     ("cdims=k", dict(compiled_dims='k'))]:
        try:
            t = med(mk(**kw), lambda: [clone(base)]); print(f"  {name:14s} {t:.2f}us ({hbm(t)*100:.1f}%)")
        except Exception as e:
            print(f"  {name:14s} ERR {str(e)[:60]}")

    def floor1(a):
        i = a[0]; _noop[(4,)](scratch); dg.fp8_gemm_nt((i["x_fp8"], i["xp"]), (i["w_fp8"], i["wp"]), i["out"]); return i["out"]
    tfloor = med(floor1, lambda: [clone(base)])
    print(f"== FLOOR (1 tiny kernel + gemm) = {tfloor:.2f}us ({hbm(tfloor)*100:.1f}%)")

    orig = dg.get_num_sms()
    print(f"== set_num_sms sweep (default={orig}) ==")
    for nsm in (148, 132, 120, 100):
        try:
            dg.set_num_sms(nsm); t = med(mk(), lambda: [clone(base)]); print(f"  num_sms={nsm}: {t:.2f}us ({hbm(t)*100:.1f}%)")
        except Exception as e:
            print(f"  num_sms={nsm}: ERR {str(e)[:50]}")
    dg.set_num_sms(orig)
