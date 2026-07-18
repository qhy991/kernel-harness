"""v2: shave the pre-GEMM host gap by calling deep_gemm._C.fp8_fp4_gemm_nt directly."""
import importlib.util, sys, statistics
from pathlib import Path
import torch
from torch.utils.cpp_extension import load
H = Path("/home/qinhaiyan/Kernel-Harness/testbench/harness")
ART = Path(__file__).resolve().parent
def load_m(n):
    s = importlib.util.spec_from_file_location(f"_p_{n}", H / f"{n}.py"); m = importlib.util.module_from_spec(s); sys.modules[s.name] = m; s.loader.exec_module(m); return m
sys.path[:] = [p for p in sys.path if p and Path(p).resolve() != H]
ops = load_m("glm52_ops"); timing = load_m("timing")
import deep_gemm as dg
from deep_gemm import get_mn_major_tma_aligned_packed_ue8m0_tensor as packt
dev = torch.device("cuda:0")
_ext = load(name="scale_pack_probe", sources=[str(ART / "scale_pack.cu")], verbose=False)
_C = dg._C
def clone(d): return {k: (v.clone() if torch.is_tensor(v) else v) for k, v in d.items()}
bench = timing.bench_gpu_time_with_cupti if timing._HAVE_CUPTI else timing.bench_time_with_cuda_events
def med(fn, setup, rep=120): return statistics.median(bench(fn, warmup=20, rep=rep, setup=setup, device=dev)) * 1e3
def refpack_w(w, N): return packt(w.index_select(-2, torch.arange(N, device=dev) // 128))

def cand_wrapper(ins):
    xp, wp = _ext.pack_scales(ins["x_scale"], ins["w_scale"])
    dg.fp8_gemm_nt((ins["x_fp8"], xp), (ins["w_fp8"], wp), ins["out"], compiled_dims='nk')
    return ins["out"]

def cand_directC(ins):
    xp, wp = _ext.pack_scales(ins["x_scale"], ins["w_scale"])
    _C.fp8_fp4_gemm_nt(ins["x_fp8"], xp, ins["w_fp8"], wp, ins["out"], None, None, None, None, 'nk', False)
    return ins["out"]

for M in (16, 32):
    ins = ops.build_inputs("o_proj", "decode", M, ops.DEFAULT_S, dev, 0)
    N = ins["w_fp8"].shape[0]
    byts = ops.cost("o_proj", "decode", M, ops.DEFAULT_S)[1]
    tgt = byts / (0.35 * 8e12) * 1e6
    def hbm(us): return byts / (us * 1e-6) / 8e12
    ref = torch.empty_like(ins["out"]); dg.fp8_gemm_nt((ins["x_fp8"], ins["x_scale"]), (ins["w_fp8"], ins["w_scale"]), ref); ref = ref.clone()
    print(f"\n########## M={M}  target<={tgt:.2f}us ##########")
    for name, fn in [("wrapper fp8_gemm_nt", cand_wrapper), ("direct _C.fp8_fp4_gemm_nt", cand_directC)]:
        out = torch.empty_like(ins["out"]).fill_(float("nan"))
        i2 = clone(ins); i2["out"] = out; fn(i2); torch.cuda.synchronize()
        cd = ops.calc_diff(ref.reshape(-1).float(), out.reshape(-1).float())
        # take several medians to gauge stability
        ts = [med(lambda a: fn(a[0]), lambda: [clone(ins)]) for _ in range(3)]
        t = min(ts)
        flag = "  <-- OK" if t <= tgt else "  MISS"
        print(f"  {name:26s}: full={t:.2f}us (best of {[round(x,2) for x in ts]}) ({hbm(t)*100:.1f}%) cd={cd:.1e}{flag}")
