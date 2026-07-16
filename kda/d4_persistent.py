"""D4 prototype: persistent / grouped-scheduling masked FP8 grouped GEMM.

A fixed grid of NUM_PROG CTAs each walks a strided range of LIVE
(expert, m_block, n_block) tiles, enumerated on-device from masked_m — dead row
blocks are never scheduled (vs the shipped kernel, which launches every tile and
early-returns the dead ones). Same in-kernel UE8M0 decode, same FP32 accumulate,
same 128-row block-granular write contract. Compared against the shipped kernel on
each shape with a cold-L2 flush. Ranking only — promotion needs evaluate.py.

Run: CUDA_VISIBLE_DEVICES=3 <venv-python> kda/d4_persistent.py
"""
import importlib.util
import json
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "testbench"))
from harness.inputs import resolve_axes  # noqa: E402

TASK = ROOT / "testbench/tasks/glm52/moe_gate_proj_prefill"
spec = importlib.util.spec_from_file_location("_sol", TASK / "solution.py")
sol = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sol)
SHIPPED = sol._masked_grouped_gemm_kernel
ORACLE = sol._dequant_matmul_reference
SBK, RB = sol._SCALE_BLOCK_K, sol._ROW_BLOCK

defn = json.loads((TASK / "definition.json").read_text())
ns = {"__name__": "<ref>", "__file__": "reference.py"}
exec(compile(defn["reference"], "<ref>", "exec"), ns)
get_inputs = ns["get_inputs"]
DEV = torch.device("cuda")
NUM_SMS = torch.cuda.get_device_properties(DEV).multi_processor_count
_FLUSH = torch.empty(256 * 1024 * 1024 // 4, dtype=torch.float32, device=DEV)


@triton.jit
def _persistent_kernel(
    a_ptr, b_ptr, out_ptr, a_s_ptr, b_s_ptr, masked_m_ptr,
    Mp, N, K, NUM_PROG,
    stride_ae, stride_am, stride_ak,
    stride_be, stride_bn, stride_bk,
    stride_oe, stride_om, stride_on,
    stride_ase, stride_asm, stride_asl,
    stride_bse, stride_bsn, stride_bsl,
    E: tl.constexpr, TILES_N: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ROW_ROUND: tl.constexpr,
):
    pid = tl.program_id(0)
    # total live tiles across experts (data-dependent, from masked_m on device)
    total = 0
    for e in range(0, E):
        valid = tl.load(masked_m_ptr + e).to(tl.int32)
        wr = tl.minimum(((valid + (ROW_ROUND - 1)) // ROW_ROUND) * ROW_ROUND, Mp)
        total += ((wr + (BLOCK_M - 1)) // BLOCK_M) * TILES_N

    offs_m0 = tl.arange(0, BLOCK_M)
    offs_n0 = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    num_k_tiles = K // BLOCK_K

    tile = pid
    while tile < total:
        # branchless decode: linear live-tile index -> (e_sel, m_sel, n_sel)
        accum = 0
        e_sel = 0
        m_sel = 0
        n_sel = 0
        found = 0
        for e in range(0, E):
            valid = tl.load(masked_m_ptr + e).to(tl.int32)
            wr = tl.minimum(((valid + (ROW_ROUND - 1)) // ROW_ROUND) * ROW_ROUND, Mp)
            live_m = (wr + (BLOCK_M - 1)) // BLOCK_M
            cnt = live_m * TILES_N
            local = tile - accum
            in_rng = (found == 0) & (tile >= accum) & (tile < accum + cnt)
            e_sel = tl.where(in_rng, e, e_sel)
            m_sel = tl.where(in_rng, local // TILES_N, m_sel)
            n_sel = tl.where(in_rng, local % TILES_N, n_sel)
            found = tl.where(in_rng, 1, found)
            accum += cnt

        offs_m = m_sel * BLOCK_M + offs_m0
        offs_n = n_sel * BLOCK_N + offs_n0
        a_base = a_ptr + e_sel * stride_ae
        b_base = b_ptr + e_sel * stride_be
        as_base = a_s_ptr + e_sel * stride_ase
        bs_base = b_s_ptr + e_sel * stride_bse
        m_mask = offs_m < Mp
        n_mask = offs_n < N

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for kt in range(0, num_k_tiles):
            k0 = kt * BLOCK_K
            lane = kt // 4
            shift = (kt % 4) * 8
            a_ptrs = a_base + offs_m[:, None] * stride_am + (k0 + offs_k)[None, :] * stride_ak
            b_ptrs = b_base + (k0 + offs_k)[:, None] * stride_bk + offs_n[None, :] * stride_bn
            a_tile = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
            b_tile = tl.load(b_ptrs, mask=n_mask[None, :], other=0.0)
            prod = tl.dot(a_tile, b_tile, out_dtype=tl.float32)
            a_pk = tl.load(as_base + offs_m * stride_asm + lane * stride_asl, mask=m_mask, other=0)
            b_pk = tl.load(bs_base + offs_n * stride_bsn + lane * stride_bsl, mask=n_mask, other=0)
            a_sc = (((a_pk >> shift) & 0xFF) << 23).to(tl.float32, bitcast=True)
            b_sc = (((b_pk >> shift) & 0xFF) << 23).to(tl.float32, bitcast=True)
            acc += prod * a_sc[:, None] * b_sc[None, :]

        out_ptrs = out_ptr + e_sel * stride_oe + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
        tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])
        tile += NUM_PROG


def launch_persistent(inp, out, num_prog, bm=64, bn=128, nw=4, nsg=4):
    a, as_, b, bs = inp["a_fp8"], inp["a_s"], inp["b_fp8"], inp["b_s"]
    mm = inp["masked_m"].to(torch.int32)
    E, Mp, N = out.shape
    Kc = a.shape[-1]
    tiles_n = triton.cdiv(N, bn)
    _persistent_kernel[(num_prog,)](
        a, b, out, as_, bs, mm, Mp, N, Kc, num_prog,
        a.stride(0), a.stride(1), a.stride(2),
        b.stride(0), b.stride(1), b.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        as_.stride(0), as_.stride(1), as_.stride(2),
        bs.stride(0), bs.stride(1), bs.stride(2),
        E=E, TILES_N=tiles_n,
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=SBK, ROW_ROUND=RB,
        num_warps=nw, num_stages=nsg,
    )


def launch_shipped(inp, out, bm=64, bn=128, nw=4, nsg=4):
    a, as_, b, bs = inp["a_fp8"], inp["a_s"], inp["b_fp8"], inp["b_s"]
    mm = inp["masked_m"].to(torch.int32)
    E, Mp, N = out.shape
    Kc = a.shape[-1]
    grid = (E, triton.cdiv(Mp, bm), triton.cdiv(N, bn))
    SHIPPED[grid](
        a, b, out, as_, bs, mm, Mp, N, Kc,
        a.stride(0), a.stride(1), a.stride(2),
        b.stride(0), b.stride(1), b.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        as_.stride(0), as_.stride(1), as_.stride(2),
        bs.stride(0), bs.stride(1), bs.stride(2),
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=SBK, ROW_ROUND=RB,
        num_warps=nw, num_stages=nsg,
    )


def check(inp, launch_fn):
    out = inp["out"].clone()
    launch_fn(inp, out)
    torch.cuda.synchronize()
    orc = ORACLE(inp["a_fp8"], inp["a_s"], inp["b_fp8"], inp["b_s"], inp["out"].clone(), inp["masked_m"])
    return (out.float() - orc.float()).abs().max().item()


def time_us(inp, launch_fn, reps=60, wu=12):
    for _ in range(wu):
        launch_fn(inp, inp["out"].clone())
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(reps):
        o = inp["out"].clone()
        _FLUSH.zero_()
        s.record()
        launch_fn(inp, o)
        e.record()
        e.synchronize()
        ts.append(s.elapsed_time(e) * 1000)
    ts.sort()
    return ts[len(ts) // 2]


def main():
    inputs = {M: get_inputs(dict(resolve_axes(defn, {"M": M})), DEV) for M in (1024, 2048, 4096)}
    print(f"NUM_SMS={NUM_SMS}")

    # correctness of the persistent kernel on every shape (a few NUM_PROG values)
    print("\n=== correctness (persistent vs oracle) ===")
    for M in (1024, 2048, 4096):
        for np_ in (NUM_SMS, NUM_SMS * 2):
            ma = check(inputs[M], lambda inp, o, n=np_: launch_persistent(inp, o, n))
            print(f"  M={M} NUM_PROG={np_}: max_abs={ma:.6f}")

    # timing: shipped vs persistent for a sweep of NUM_PROG, per shape
    print("\n=== timing (median us, cold-L2) ===")
    print(f"{'M':>5} | {'shipped':>8} | " + " ".join(f"P={n:<4}" for n in
          (NUM_SMS, NUM_SMS * 2, 296, 384, 512)))
    for M in (1024, 2048, 4096):
        sh = time_us(inputs[M], lambda inp, o: launch_shipped(inp, o))
        cells = []
        for np_ in (NUM_SMS, NUM_SMS * 2, 296, 384, 512):
            us = time_us(inputs[M], lambda inp, o, n=np_: launch_persistent(inp, o, n))
            cells.append(f"{us:7.2f}")
        print(f"{M:>5} | {sh:8.2f} | " + " ".join(cells))


if __name__ == "__main__":
    main()
