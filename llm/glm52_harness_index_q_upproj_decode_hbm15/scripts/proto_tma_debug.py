"""Debug: isolate whether proto_tma's diff=1.0 is the TMA load or the
transposed-output (dot(w,trans(x)) + transposed store) formulation."""
from __future__ import annotations
import importlib.util, sys
from pathlib import Path
import torch, triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

H = Path("/home/qinhaiyan/Kernel-Harness/testbench/harness")
def load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s)
    sys.modules[n] = m; s.loader.exec_module(m); return m
ops = load("_o", H / "glm52_ops.py")


@triton.jit
def _reg_transposed(w_ptr, x_ptr, sx_ptr, sw_ptr, o_ptr, M, N, K,
                    wn, wk, xm, xk, sxm, sxk, swn, swk, om, on,
                    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    n_tile = tl.program_id(0)
    n0 = n_tile * BLOCK_N
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = n0 + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m < M
    n_blk = n0 // 128
    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    for kb in tl.range(0, K // BLOCK_K):
        k0 = kb * BLOCK_K
        w_t = tl.load(w_ptr + offs_n[:, None] * wn + (k0 + offs_k)[None, :] * wk)  # [BN,BK]
        x_t = tl.load(x_ptr + offs_m[:, None] * xm + (k0 + offs_k)[None, :] * xk,
                      mask=m_mask[:, None], other=0.0)                             # [BM,BK]
        dot = tl.dot(w_t, tl.trans(x_t), out_dtype=tl.float32)                     # [BN,BM]
        sx = tl.load(sx_ptr + offs_m * sxm + kb * sxk, mask=m_mask, other=0.0)
        sw = tl.load(sw_ptr + n_blk * swn + kb * swk)
        acc += dot * (sw * sx[None, :])
    tl.store(o_ptr + offs_n[:, None] * on + offs_m[None, :] * om,
             acc.to(tl.bfloat16), mask=m_mask[None, :])


@triton.jit
def _tma_transposed(w_desc, x_ptr, sx_ptr, sw_ptr, o_ptr, M, N, K,
                    xm, xk, sxm, sxk, swn, swk, om, on,
                    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    n_tile = tl.program_id(0)
    n0 = n_tile * BLOCK_N
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = n0 + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m < M
    n_blk = n0 // 128
    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    for kb in tl.range(0, K // BLOCK_K):
        k0 = kb * BLOCK_K
        w_t = tl.load_tensor_descriptor(w_desc, [n0, k0])                          # [BN,BK]
        x_t = tl.load(x_ptr + offs_m[:, None] * xm + (k0 + offs_k)[None, :] * xk,
                      mask=m_mask[:, None], other=0.0)
        dot = tl.dot(w_t, tl.trans(x_t), out_dtype=tl.float32)
        sx = tl.load(sx_ptr + offs_m * sxm + kb * sxk, mask=m_mask, other=0.0)
        sw = tl.load(sw_ptr + n_blk * swn + kb * swk)
        acc += dot * (sw * sx[None, :])
    tl.store(o_ptr + offs_n[:, None] * on + offs_m[None, :] * om,
             acc.to(tl.bfloat16), mask=m_mask[None, :])


def cd(a, b):
    a = a.double(); b = b.double()
    return (((a - b) ** 2).sum() / ((a ** 2).sum() + (b ** 2).sum())).item()


def main():
    triton.set_allocator(lambda size, align, stream: torch.empty(size, dtype=torch.int8, device="cuda"))
    dev = torch.device("cuda:0")
    M = 16; BN = 64; BK = 128
    inp = ops.build_inputs("index_q_upproj", "decode", M, device=dev, seed=0)
    ref = ops.reference("index_q_upproj", "decode",
                        {k: (v.clone() if torch.is_tensor(v) else v) for k, v in inp.items()}).clone()
    x = inp["x_fp8"]; w = inp["w_fp8"]; sx = inp["x_scale"]; sw = inp["w_scale"]
    K = x.shape[1]; N = w.shape[0]; BM = 16

    # regular-load transposed kernel
    out1 = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
    _reg_transposed[(N // BN,)](w, x, sx, sw, out1, M, N, K,
        w.stride(0), w.stride(1), x.stride(0), x.stride(1),
        sx.stride(0), sx.stride(1), sw.stride(0), sw.stride(1),
        out1.stride(0), out1.stride(1),
        BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK, num_warps=4, num_stages=3)
    torch.cuda.synchronize()
    print("reg-transposed diff:", cd(out1, ref))

    # TMA transposed kernel
    out2 = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
    w_desc = TensorDescriptor.from_tensor(w, [BN, BK])
    _tma_transposed[(N // BN,)](w_desc, x, sx, sw, out2, M, N, K,
        x.stride(0), x.stride(1), sx.stride(0), sx.stride(1),
        sw.stride(0), sw.stride(1), out2.stride(0), out2.stride(1),
        BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK, num_warps=4, num_stages=3)
    torch.cuda.synchronize()
    print("tma-transposed diff:", cd(out2, ref))

    print("ref[0,:6] ", ref[0, :6].float().tolist())
    print("reg[0,:6] ", out1[0, :6].float().tolist())
    print("tma[0,:6] ", out2[0, :6].float().tolist())
    print("reg nonzero frac:", (out1 != 0).float().mean().item())
    print("tma nonzero frac:", (out2 != 0).float().mean().item())


if __name__ == "__main__":
    main()
