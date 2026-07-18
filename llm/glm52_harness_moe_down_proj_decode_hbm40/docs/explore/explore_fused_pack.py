"""Fused single-launch pack (x + w-expand) -> byte-equal check + end-to-end latency."""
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
def _pack_xw_kernel(
    xsc_ptr, wsc_ptr, xs_ptr, ws_ptr,
    XM: tl.constexpr, NB: tl.constexpr, EXPAND: tl.constexpr,
    sx_e, sx_m, sx_k, sw_e, sw_b, sw_k,
    so_xe, so_xm, so_xk, so_we, so_wn, so_wk,
    BM: tl.constexpr, BB: tl.constexpr, BR: tl.constexpr,
):
    e = tl.program_id(0); k4 = tl.program_id(1)
    # ---- x pack: (XM rows) ----
    offs_m = tl.arange(0, BM); mx = offs_m < XM
    xin = xsc_ptr + e * sx_e + offs_m * sx_m + (4 * k4) * sx_k
    xacc = tl.zeros((BM,), dtype=tl.int32)
    for j in tl.static_range(4):
        f = tl.load(xin + j * sx_k, mask=mx, other=0.0)
        xacc = xacc | (((f.to(tl.int32, bitcast=True) >> 23) & 0xFF) << (8 * j))
    tl.store(xs_ptr + e * so_xe + offs_m * so_xm + k4 * so_xk, xacc, mask=mx)
    # ---- w pack + 128x row expand: (NB blocks) ----
    offs_b = tl.arange(0, BB); mb = offs_b < NB
    win = wsc_ptr + e * sw_e + offs_b * sw_b + (4 * k4) * sw_k
    wacc = tl.zeros((BB,), dtype=tl.int32)
    for j in tl.static_range(4):
        f = tl.load(win + j * sw_k, mask=mb, other=0.0)
        wacc = wacc | (((f.to(tl.int32, bitcast=True) >> 23) & 0xFF) << (8 * j))
    offs_r = tl.arange(0, BR)
    n2d = offs_b[:, None] * EXPAND + offs_r[None, :]
    val2d = wacc[:, None] + tl.zeros((BB, BR), dtype=tl.int32)
    m2d = mb[:, None] & (offs_r[None, :] < EXPAND)
    tl.store(ws_ptr + e * so_we + n2d * so_wn + k4 * so_wk, val2d, mask=m2d)


def pack_xw(xsc, wsc, expand=128):
    E, XM, KB = xsc.shape; K4 = KB // 4
    NB = wsc.shape[1]; N = NB * expand
    xs = torch.empty_strided((E, XM, K4), (XM * K4, 1, XM), dtype=torch.int32, device=xsc.device)
    ws = torch.empty_strided((E, N, K4), (N * K4, 1, N), dtype=torch.int32, device=wsc.device)
    _pack_xw_kernel[(E, K4)](
        xsc, wsc, xs, ws, XM, NB, expand,
        xsc.stride(0), xsc.stride(1), xsc.stride(2), wsc.stride(0), wsc.stride(1), wsc.stride(2),
        xs.stride(0), xs.stride(1), xs.stride(2), ws.stride(0), ws.stride(1), ws.stride(2),
        BM=triton.next_power_of_2(XM), BB=triton.next_power_of_2(NB), BR=triton.next_power_of_2(expand))
    return xs, ws


def bench(fn, reps=9):
    s=[tb.time_runnable(fn, warmup=5, rep=40, device=DEV) for _ in range(reps)]; return statistics.median(s)*1e3

for M in (16, 32):
    inp = ops.build_inputs("moe_down", "decode", M, ops.DEFAULT_S, DEV, 0)
    xsc, wsc = inp["x_scale"], inp["w_scale"]
    xs_ref = PACK(xsc); ws_ref = PACK(wsc.repeat_interleave(128, dim=1))
    xs_mine, ws_mine = pack_xw(xsc, wsc)
    print(f"\n== M={M} ==  fused pack byte-equal x:{torch.equal(xs_mine,xs_ref)} w:{torch.equal(ws_mine,ws_ref)}")
    tp = bench(lambda: pack_xw(xsc, wsc))
    xfp,wfp,out,mm,em = inp["x_fp8"],inp["w_fp8"],inp["out"],inp["masked_m"],inp["expected_m"]
    def e2e():
        xs, ws = pack_xw(xsc, wsc)
        deep_gemm.fp8_m_grouped_gemm_nt_masked((xfp,xs),(wfp,ws),out,mm,em,disable_ue8m0_cast=True)
        return out
    te2e = bench(e2e)
    byts = ops.cost("moe_down","decode",M)[1]; ceil = byts/(0.4*ops.HBM_BYTES_PER_S)*1e6
    hbm = byts/(te2e*1e-6)/ops.HBM_BYTES_PER_S*100
    flag = "  <== UNDER CEIL, >=40% HBM!" if te2e < ceil else "  (over ceil)"
    print(f"  fused pack: {tp:.2f}us   end-to-end: {te2e:.2f}us (ceil {ceil:.2f})  HBM={hbm:.1f}%{flag}")
