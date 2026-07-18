"""Prototype real candidate variants: minimal-host-op per-call repack + nk GEMM.
Goal: full pipeline <= 36.13us(M16)/36.29us(M32) with calc_diff<=5e-6, stateless."""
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
from deep_gemm.utils import get_tma_aligned_size
dev = torch.device("cuda:0")
def clone(d): return {k: (v.clone() if torch.is_tensor(v) else v) for k, v in d.items()}
bench = timing.bench_gpu_time_with_cupti if timing._HAVE_CUPTI else timing.bench_time_with_cuda_events
def med(fn, setup, rep=80): return statistics.median(bench(fn, warmup=12, rep=rep, setup=setup, device=dev)) * 1e3
def refpack_w(w, N): return packt(w.index_select(-2, torch.arange(N, device=dev) // 128))


@triton.jit
def _pack_scale_kernel(s_ptr, out_ptr, n_rows, stride_row, stride_k, ROWS_PER_BLK: tl.constexpr, BLK: tl.constexpr):
    # grid=(cdiv(n_rows,BLK), 32). out flat [32, n_rows]; out[kp,row]=packed int32.
    # For weights ROWS_PER_BLK=128 (block scale repeated); for activations ROWS_PER_BLK=1.
    pid = tl.program_id(0); kp = tl.program_id(1)
    rows = pid * BLK + tl.arange(0, BLK)
    mask = rows < n_rows
    src_row = rows // ROWS_PER_BLK
    acc = tl.zeros((BLK,), dtype=tl.int32)
    for j in tl.static_range(4):
        s = tl.load(s_ptr + src_row * stride_row + (4 * kp + j) * stride_k, mask=mask, other=0.0)
        e = (s.to(tl.int32, bitcast=True) >> 23) & 0xFF
        acc = acc | (e << (8 * j))
    tl.store(out_ptr + kp * n_rows + rows, acc, mask=mask)


def pack_one(scale, n_rows, rows_per_blk, blk):
    buf = torch.empty(32, n_rows, dtype=torch.int32, device=scale.device)
    _pack_scale_kernel[(triton.cdiv(n_rows, blk), 32)](scale, buf, n_rows, scale.stride(0), scale.stride(1),
                                                       ROWS_PER_BLK=rows_per_blk, BLK=blk)
    return buf.t()


# combined single-alloc, two-launch
def full_candidate(ins, cdims):
    x_scale, w_scale = ins["x_scale"], ins["w_scale"]
    M = x_scale.shape[0]; N = ins["w_fp8"].shape[0]
    AM = get_tma_aligned_size(M, 4)
    combined = torch.empty(32 * (AM + N), dtype=torch.int32, device=dev)
    xb = combined[:32 * AM].view(32, AM); wb = combined[32 * AM:].view(32, N)
    _pack_scale_kernel[(1, 32)](x_scale, xb, M, x_scale.stride(0), x_scale.stride(1), ROWS_PER_BLK=1, BLK=triton.next_power_of_2(M))
    _pack_scale_kernel[(N // 128, 32)](w_scale, wb, N, w_scale.stride(0), w_scale.stride(1), ROWS_PER_BLK=128, BLK=128)
    xp = xb.t()[:M]; wp = wb.t()
    dg.fp8_gemm_nt((ins["x_fp8"], xp), (ins["w_fp8"], wp), ins["out"], compiled_dims=cdims)
    return ins["out"]


for M in (16, 32):
    ins = ops.build_inputs("o_proj", "decode", M, ops.DEFAULT_S, dev, 0)
    N = ins["w_fp8"].shape[0]
    byts = ops.cost("o_proj", "decode", M, ops.DEFAULT_S)[1]
    tgt = byts / (0.35 * 8e12) * 1e6
    def hbm(us): return byts / (us * 1e-6) / 8e12
    ref = torch.empty_like(ins["out"]); dg.fp8_gemm_nt((ins["x_fp8"], ins["x_scale"]), (ins["w_fp8"], ins["w_scale"]), ref); ref = ref.clone()
    print(f"\n########## M={M}  target<={tgt:.2f}us ##########")
    for cdims in ('nk', 'k', ''):
        out = torch.empty_like(ins["out"]).fill_(float("nan"))
        i2 = clone(ins); i2["out"] = out
        full_candidate(i2, cdims); torch.cuda.synchronize()
        cd = ops.calc_diff(ref.reshape(-1).float(), out.reshape(-1).float())
        t = med(lambda a: full_candidate(a[0], cdims), lambda: [clone(ins)])
        flag = "OK<=tgt" if t <= tgt else "MISS"
        print(f"  combined 2-launch, cdims={cdims or 'default':8s}: full={t:.2f}us ({hbm(t)*100:.1f}%) calc_diff={cd:.2e}  [{flag}]")
