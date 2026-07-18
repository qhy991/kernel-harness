"""Fused-repack prototype: minimal-launch per-call packing of float32 ue8m0 scales
into DeepGEMM's packed-int32 layout, then packed fp8_gemm_nt. Measures correctness
(calc_diff vs the float32-scale reference) and rough cold-L2 device-kernel median.
"""
import importlib.util, sys, statistics
from pathlib import Path
import torch
import triton
import triton.language as tl

H = Path("/home/qinhaiyan/Kernel-Harness/testbench/harness")
def load(n):
    s = importlib.util.spec_from_file_location(f"_p_{n}", H / f"{n}.py")
    m = importlib.util.module_from_spec(s); sys.modules[s.name] = m; s.loader.exec_module(m); return m
sys.path[:] = [p for p in sys.path if p and Path(p).resolve() != H]
ops = load("glm52_ops"); timing = load("timing")
import deep_gemm
from deep_gemm import get_mn_major_tma_aligned_packed_ue8m0_tensor as packt
dev = torch.device("cuda:0")
def clone(d): return {k: (v.clone() if torch.is_tensor(v) else v) for k, v in d.items()}
bench = timing.bench_gpu_time_with_cupti if timing._HAVE_CUPTI else timing.bench_time_with_cuda_events
def med(fn, setup, rep=60): return statistics.median(bench(fn, warmup=10, rep=rep, setup=setup, device=dev)) * 1e3


@triton.jit
def _pack_w_kernel(ws_ptr, out_ptr, N, stride_wb, stride_wk, BLOCK_N: tl.constexpr):
    # grid = (N // BLOCK_N, KP=32). out is flat [32, N] (kp-major); out[kp,n] = packed int32.
    pid_n = tl.program_id(0); kp = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    block_id = offs_n // 128
    acc = tl.zeros((BLOCK_N,), dtype=tl.int32)
    for j in tl.static_range(4):
        s = tl.load(ws_ptr + block_id * stride_wb + (4 * kp + j) * stride_wk)
        e = (s.to(tl.int32, bitcast=True) >> 23) & 0xFF
        acc = acc | (e << (8 * j))
    tl.store(out_ptr + kp * N + offs_n, acc)


@triton.jit
def _pack_x_kernel(xs_ptr, out_ptr, M, stride_xm, stride_xk, ALIGN_M: tl.constexpr, BLOCK_M: tl.constexpr):
    # grid = (KP=32,). out is flat [32, ALIGN_M]; out[kp,m] = packed int32 for token m.
    kp = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    mask = offs_m < M
    acc = tl.zeros((BLOCK_M,), dtype=tl.int32)
    for j in tl.static_range(4):
        s = tl.load(xs_ptr + offs_m * stride_xm + (4 * kp + j) * stride_xk, mask=mask, other=0.0)
        e = (s.to(tl.int32, bitcast=True) >> 23) & 0xFF
        acc = acc | (e << (8 * j))
    tl.store(out_ptr + kp * ALIGN_M + offs_m, acc, mask=mask)


def pack_w_fused(w_scale, N):
    KP = w_scale.shape[1] // 4  # 128//4 = 32
    buf = torch.empty(KP, N, dtype=torch.int32, device=w_scale.device)
    _pack_w_kernel[(N // 128, KP)](w_scale, buf, N, w_scale.stride(0), w_scale.stride(1), BLOCK_N=128)
    return buf.t()  # [N, KP] strides (1, N)


def pack_x_fused(x_scale, M):
    KP = x_scale.shape[1] // 4
    from deep_gemm.utils import get_tma_aligned_size
    AM = get_tma_aligned_size(M, 4)
    buf = torch.zeros(KP, AM, dtype=torch.int32, device=x_scale.device)
    BLOCK_M = triton.next_power_of_2(M)
    _pack_x_kernel[(KP,)](x_scale, buf, M, x_scale.stride(0), x_scale.stride(1), ALIGN_M=AM, BLOCK_M=BLOCK_M)
    return buf.t()[:M]  # [M, KP]


for M in (16, 32):
    ins = ops.build_inputs("o_proj", "decode", M, ops.DEFAULT_S, dev, 0)
    N = ins["w_fp8"].shape[0]
    ref = torch.empty_like(ins["out"]); deep_gemm.fp8_gemm_nt((ins["x_fp8"], ins["x_scale"]), (ins["w_fp8"], ins["w_scale"]), ref); ref = ref.clone()

    # validate fused packers match the C packer exactly
    xp_c = packt(ins["x_scale"]); wp_c = packt(ins["w_scale"].index_select(-2, torch.arange(N, device=dev) // 128))
    xp_f = pack_x_fused(ins["x_scale"], M); wp_f = pack_w_fused(ins["w_scale"], N)
    print(f"\n===== M={M} =====")
    print(f"  fused x matches C: {torch.equal(xp_f, xp_c)}  shape {tuple(xp_f.shape)}{xp_f.stride()} vs {tuple(xp_c.shape)}{xp_c.stride()}")
    print(f"  fused w matches C: {torch.equal(wp_f, wp_c)}  shape {tuple(wp_f.shape)}{wp_f.stride()} vs {tuple(wp_c.shape)}{wp_c.stride()}")

    out = torch.empty_like(ins["out"]).fill_(float("nan"))
    deep_gemm.fp8_gemm_nt((ins["x_fp8"], xp_f), (ins["w_fp8"], wp_f), out); torch.cuda.synchronize()
    cd = ops.calc_diff(ref.reshape(-1).float(), out.reshape(-1).float())
    print(f"  fused-repack GEMM calc_diff={cd:.3e}")

    byts = ops.cost("o_proj", "decode", M, ops.DEFAULT_S)[1]
    def hbm(us): return byts / (us * 1e-6) / 8.0e12
    def fullc(a):
        i = a[0]
        xpp = pack_x_fused(i["x_scale"], M); wpp = pack_w_fused(i["w_scale"], N)
        deep_gemm.fp8_gemm_nt((i["x_fp8"], xpp), (i["w_fp8"], wpp), i["out"]); return i["out"]
    t_full = med(fullc, lambda: [clone(ins)])
    t_repack = med(lambda a: (pack_x_fused(a[0]["x_scale"], M), pack_w_fused(a[0]["w_scale"], N)), lambda: [clone(ins)])
    print(f"  fused repack_alone={t_repack:.2f}us   full(repack+gemm)={t_full:.2f}us ({hbm(t_full)*100:.1f}% HBM)   target<=36.2us(35%)")
