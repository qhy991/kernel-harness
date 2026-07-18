"""Validate + time custom Triton scale-pack kernels against DeepGEMM's PACK.
Goal: produce xs (E,128,4) and ws (E,6144,4) int32 mn-major, byte-identical to
get_mn_major_tma_aligned_packed_ue8m0_tensor, in minimal device time.  (NOT candidate.)
"""
from __future__ import annotations
import importlib.util, sys, statistics
from pathlib import Path
H = Path("/home/qinhaiyan/Kernel-Harness/testbench/harness")
def L(n):
    s=importlib.util.spec_from_file_location(f"_x_{n}",H/f"{n}.py");m=importlib.util.module_from_spec(s)
    sys.modules[f"_x_{n}"]=m;s.loader.exec_module(m);return m
import torch, triton, triton.language as tl
ops=L("glm52_ops"); tb=L("timing"); import deep_gemm
DEV=torch.device("cuda:0"); PACK=deep_gemm.get_mn_major_tma_aligned_packed_ue8m0_tensor


@triton.jit
def _pack_x_kernel(xsc_ptr, xs_ptr, MN: tl.constexpr, K4: tl.constexpr,
                   s_e_in, s_m_in, s_k_in, s_e_out, s_m_out, s_k_out,
                   BLOCK_M: tl.constexpr):
    e = tl.program_id(0); k4 = tl.program_id(1)
    offs_m = tl.arange(0, BLOCK_M)
    mask = offs_m < MN
    base_in = xsc_ptr + e * s_e_in + offs_m * s_m_in + (4 * k4) * s_k_in
    acc = tl.zeros((BLOCK_M,), dtype=tl.int32)
    for j in tl.static_range(4):
        f = tl.load(base_in + j * s_k_in, mask=mask, other=0.0)
        b = (f.to(tl.int32, bitcast=True) >> 23) & 0xFF
        acc = acc | (b << (8 * j))
    tl.store(xs_ptr + e * s_e_out + offs_m * s_m_out + k4 * s_k_out, acc, mask=mask)


@triton.jit
def _pack_w_expand_kernel(wsc_ptr, ws_ptr, NB: tl.constexpr, K4: tl.constexpr, EXPAND: tl.constexpr,
                          s_e_in, s_b_in, s_k_in, s_e_out, s_n_out, s_k_out,
                          BLOCK_R: tl.constexpr):
    e = tl.program_id(0); b = tl.program_id(1); k4 = tl.program_id(2)
    base_in = wsc_ptr + e * s_e_in + b * s_b_in + (4 * k4) * s_k_in
    acc = tl.zeros((1,), dtype=tl.int32)
    for j in tl.static_range(4):
        f = tl.load(base_in + j * s_k_in)
        bb = (f.to(tl.int32, bitcast=True) >> 23) & 0xFF
        acc = acc | (bb << (8 * j))
    val = tl.sum(acc)  # scalar
    offs_r = tl.arange(0, BLOCK_R)
    mask = offs_r < EXPAND
    n = b * EXPAND + offs_r
    tl.store(ws_ptr + e * s_e_out + n * s_n_out + k4 * s_k_out, val, mask=mask)


def pack_x(xsc):
    E, MN, KB = xsc.shape; K4 = KB // 4
    xs = torch.empty_strided((E, MN, K4), (MN * K4, 1, MN), dtype=torch.int32, device=xsc.device)
    _pack_x_kernel[(E, K4)](xsc, xs, MN, K4,
        xsc.stride(0), xsc.stride(1), xsc.stride(2), xs.stride(0), xs.stride(1), xs.stride(2),
        BLOCK_M=triton.next_power_of_2(MN))
    return xs

def pack_w(wsc, expand=128):
    E, NB, KB = wsc.shape; K4 = KB // 4; N = NB * expand
    ws = torch.empty_strided((E, N, K4), (N * K4, 1, N), dtype=torch.int32, device=wsc.device)
    _pack_w_expand_kernel[(E, NB, K4)](wsc, ws, NB, K4, expand,
        wsc.stride(0), wsc.stride(1), wsc.stride(2), ws.stride(0), ws.stride(1), ws.stride(2),
        BLOCK_R=triton.next_power_of_2(expand))
    return ws


def bench(fn, reps=9):
    s=[tb.time_runnable(fn, warmup=5, rep=40, device=DEV) for _ in range(reps)]; return statistics.median(s)*1e3

for M in (16, 32):
    inp = ops.build_inputs("moe_down", "decode", M, ops.DEFAULT_S, DEV, 0)
    xsc, wsc = inp["x_scale"], inp["w_scale"]
    xs_ref = PACK(xsc); ws_ref = PACK(wsc.repeat_interleave(128, dim=1))
    xs_mine = pack_x(xsc); ws_mine = pack_w(wsc)
    print(f"\n== M={M} ==")
    print(f"  pack_x byte-equal: {torch.equal(xs_mine, xs_ref)}   pack_w byte-equal: {torch.equal(ws_mine, ws_ref)}")
    tx = bench(lambda: pack_x(xsc)); tw = bench(lambda: pack_w(wsc))
    print(f"  pack_x: {tx:.2f}us   pack_w: {tw:.2f}us   sum: {tx+tw:.2f}us")
    # end-to-end pack+GEMM
    xfp,wfp,out,mm,em = inp["x_fp8"],inp["w_fp8"],inp["out"],inp["masked_m"],inp["expected_m"]
    def e2e():
        xs = pack_x(xsc); ws = pack_w(wsc)
        deep_gemm.fp8_m_grouped_gemm_nt_masked((xfp,xs),(wfp,ws),out,mm,em,disable_ue8m0_cast=True)
        return out
    te2e = bench(e2e)
    byts = ops.cost("moe_down","decode",M)[1]; ceil = byts/(0.4*ops.HBM_BYTES_PER_S)*1e6
    hbm = byts/(te2e*1e-6)/ops.HBM_BYTES_PER_S*100
    flag = "  <-- UNDER CEIL, >=40% HBM" if te2e < ceil else ""
    print(f"  end-to-end pack+GEMM: {te2e:.2f}us  (ceil {ceil:.2f}us)  HBM={hbm:.1f}%{flag}")
