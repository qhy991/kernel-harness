"""Measure Direction A with a raw-CUDA single-call repack (minimal host overhead)."""
import importlib.util, sys, statistics, os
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

def clone(d): return {k: (v.clone() if torch.is_tensor(v) else v) for k, v in d.items()}
bench = timing.bench_gpu_time_with_cupti if timing._HAVE_CUPTI else timing.bench_time_with_cuda_events
def med(fn, setup, rep=100): return statistics.median(bench(fn, warmup=15, rep=rep, setup=setup, device=dev)) * 1e3
def refpack_w(w, N): return packt(w.index_select(-2, torch.arange(N, device=dev) // 128))

def candidate(ins, cdims):
    xp, wp = _ext.pack_scales(ins["x_scale"], ins["w_scale"])
    dg.fp8_gemm_nt((ins["x_fp8"], xp), (ins["w_fp8"], wp), ins["out"], compiled_dims=cdims)
    return ins["out"]

for M in (16, 32):
    ins = ops.build_inputs("o_proj", "decode", M, ops.DEFAULT_S, dev, 0)
    N = ins["w_fp8"].shape[0]
    byts = ops.cost("o_proj", "decode", M, ops.DEFAULT_S)[1]
    tgt = byts / (0.35 * 8e12) * 1e6
    def hbm(us): return byts / (us * 1e-6) / 8e12
    ref = torch.empty_like(ins["out"]); dg.fp8_gemm_nt((ins["x_fp8"], ins["x_scale"]), (ins["w_fp8"], ins["w_scale"]), ref); ref = ref.clone()
    # validate extension matches C packer exactly
    xp, wp = _ext.pack_scales(ins["x_scale"], ins["w_scale"])
    xp_c = packt(ins["x_scale"]); wp_c = refpack_w(ins["w_scale"], N)
    print(f"\n########## M={M}  target<={tgt:.2f}us ##########")
    print(f"  ext x matches C: {torch.equal(xp, xp_c)}  ({tuple(xp.shape)}{xp.stride()})   w matches C: {torch.equal(wp, wp_c)} ({tuple(wp.shape)}{wp.stride()})")
    for cdims in ('nk', ''):
        out = torch.empty_like(ins["out"]).fill_(float("nan"))
        i2 = clone(ins); i2["out"] = out; candidate(i2, cdims); torch.cuda.synchronize()
        cd = ops.calc_diff(ref.reshape(-1).float(), out.reshape(-1).float())
        t = med(lambda a: candidate(a[0], cdims), lambda: [clone(ins)])
        flag = "  <-- OK<=tgt" if t <= tgt else "  MISS"
        print(f"  raw-CUDA repack + gemm(cdims={cdims or 'def':3s}): full={t:.2f}us ({hbm(t)*100:.1f}%) calc_diff={cd:.2e}{flag}")
