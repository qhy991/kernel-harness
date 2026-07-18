"""Pack variant D: grid=(E,K4,NB) high-parallel w-pack, x folded into b==0 programs.
Byte-equal check + end-to-end latency. Also tries two-stream overlap.  (NOT candidate.)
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
def _pack_kernel_D(
    xsc_ptr, wsc_ptr, xs_ptr, ws_ptr,
    XM: tl.constexpr, EXPAND: tl.constexpr,
    sx_e, sx_m, sx_k, sw_e, sw_b, sw_k,
    so_xe, so_xm, so_xk, so_we, so_wn, so_wk,
    BR: tl.constexpr,
):
    e = tl.program_id(0); k4 = tl.program_id(1); b = tl.program_id(2)
    offs = tl.arange(0, BR)
    # w block b: one packed int32, expanded across EXPAND rows
    win = wsc_ptr + e * sw_e + b * sw_b + (4 * k4) * sw_k
    wv = tl.zeros((), dtype=tl.int32)
    for j in tl.static_range(4):
        f = tl.load(win + j * sw_k)
        wv = wv | (((f.to(tl.int32, bitcast=True) >> 23) & 0xFF) << (8 * j))
    n = b * EXPAND + offs
    tl.store(ws_ptr + e * so_we + n * so_wn + k4 * so_wk, wv + tl.zeros((BR,), tl.int32),
             mask=offs < EXPAND)
    # x pack folded into the b==0 programs (XM rows, one per lane)
    if b == 0:
        mx = offs < XM
        xin = xsc_ptr + e * sx_e + offs * sx_m + (4 * k4) * sx_k
        xacc = tl.zeros((BR,), dtype=tl.int32)
        for jx in tl.static_range(4):
            fx = tl.load(xin + jx * sx_k, mask=mx, other=0.0)
            xacc = xacc | (((fx.to(tl.int32, bitcast=True) >> 23) & 0xFF) << (8 * jx))
        tl.store(xs_ptr + e * so_xe + offs * so_xm + k4 * so_xk, xacc, mask=mx)


def pack_D(xsc, wsc, expand=128):
    E, XM, KB = xsc.shape; K4 = KB // 4; NB = wsc.shape[1]; N = NB * expand
    xs = torch.empty_strided((E, XM, K4), (XM * K4, 1, XM), dtype=torch.int32, device=xsc.device)
    ws = torch.empty_strided((E, N, K4), (N * K4, 1, N), dtype=torch.int32, device=wsc.device)
    _pack_kernel_D[(E, K4, NB)](
        xsc, wsc, xs, ws, XM, expand,
        xsc.stride(0), xsc.stride(1), xsc.stride(2), wsc.stride(0), wsc.stride(1), wsc.stride(2),
        xs.stride(0), xs.stride(1), xs.stride(2), ws.stride(0), ws.stride(1), ws.stride(2),
        BR=max(triton.next_power_of_2(expand), triton.next_power_of_2(XM)))
    return xs, ws


def bench(fn, reps=11):
    s=[tb.time_runnable(fn, warmup=5, rep=40, device=DEV) for _ in range(reps)]; return statistics.median(s)*1e3

for M in (16, 32):
    inp = ops.build_inputs("moe_down", "decode", M, ops.DEFAULT_S, DEV, 0)
    xsc, wsc = inp["x_scale"], inp["w_scale"]
    xs_ref = PACK(xsc); ws_ref = PACK(wsc.repeat_interleave(128, dim=1))
    xs_mine, ws_mine = pack_D(xsc, wsc)
    print(f"\n== M={M} ==  D byte-equal x:{torch.equal(xs_mine,xs_ref)} w:{torch.equal(ws_mine,ws_ref)}")
    tp = bench(lambda: pack_D(xsc, wsc))
    xfp,wfp,out,mm,em = inp["x_fp8"],inp["w_fp8"],inp["out"],inp["masked_m"],inp["expected_m"]
    def e2e():
        xs, ws = pack_D(xsc, wsc)
        deep_gemm.fp8_m_grouped_gemm_nt_masked((xfp,xs),(wfp,ws),out,mm,em,disable_ue8m0_cast=True)
        return out
    te2e = bench(e2e)
    byts = ops.cost("moe_down","decode",M)[1]; ceil = byts/(0.4*ops.HBM_BYTES_PER_S)*1e6
    hbm = byts/(te2e*1e-6)/ops.HBM_BYTES_PER_S*100
    flag = "  <== UNDER CEIL, >=40% HBM!" if te2e < ceil else "  (over ceil)"
    print(f"  pack_D: {tp:.2f}us   end-to-end: {te2e:.2f}us (ceil {ceil:.2f})  HBM={hbm:.1f}%{flag}")
