"""D5a probe: split-K masked FP8 grouped GEMM (partial + reduction) vs shipped.

Split-K's premise is "shorter per-CTA K-loop + more CTAs fill the machine". This
script measures BOTH (1) the split-K partial GEMM alone (each CTA does K/SPLIT_K of
the reduction and writes an FP32 partial to scratch) and (2) the FULL two-launch
pipeline (partial kernel + a reduction kernel that sums over SPLIT_K and casts to
BF16 with the 128-row write mask), checking correctness of the full pipeline against
the oracle. The partial-only rows are the falsification shortcut (partial >= shipped
=> full pipeline cannot win); the full-pipeline rows are the authoritative in-process
comparison. Ranking only — promotion needs evaluate.py.

Run: CUDA_VISIBLE_DEVICES=3 <venv-python> kda/d5a_splitk.py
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
_FLUSH = torch.empty(256 * 1024 * 1024 // 4, dtype=torch.float32, device=DEV)


@triton.jit
def _splitk_partial(
    a_ptr, b_ptr, sc_ptr, a_s_ptr, b_s_ptr, masked_m_ptr,
    Mp, N, K,
    stride_ae, stride_am, stride_ak,
    stride_be, stride_bn, stride_bk,
    stride_sk, stride_se, stride_sm, stride_sn,
    stride_ase, stride_asm, stride_asl,
    stride_bse, stride_bsn, stride_bsl,
    SPLIT_K: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ROW_ROUND: tl.constexpr,
):
    pid0 = tl.program_id(0)
    pid_e = pid0 // SPLIT_K
    pid_k = pid0 % SPLIT_K
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)
    valid = tl.load(masked_m_ptr + pid_e).to(tl.int32)
    wr = tl.minimum(((valid + (ROW_ROUND - 1)) // ROW_ROUND) * ROW_ROUND, Mp)
    if pid_m * BLOCK_M >= wr:
        return

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_base = a_ptr + pid_e * stride_ae
    b_base = b_ptr + pid_e * stride_be
    as_base = a_s_ptr + pid_e * stride_ase
    bs_base = b_s_ptr + pid_e * stride_bse
    m_mask = offs_m < Mp
    n_mask = offs_n < N

    num_k_tiles = K // BLOCK_K
    kpb = num_k_tiles // SPLIT_K
    kt0 = pid_k * kpb
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for j in range(0, kpb):
        kt = kt0 + j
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
    sc_ptrs = (sc_ptr + pid_k * stride_sk + pid_e * stride_se
               + offs_m[:, None] * stride_sm + offs_n[None, :] * stride_sn)
    tl.store(sc_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _splitk_reduce(
    sc_ptr, out_ptr, masked_m_ptr, Mp, N,
    stride_sk, stride_se, stride_sm, stride_sn,
    stride_oe, stride_om, stride_on,
    SPLIT_K: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, ROW_ROUND: tl.constexpr,
):
    pid_e = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)
    valid = tl.load(masked_m_ptr + pid_e).to(tl.int32)
    wr = tl.minimum(((valid + (ROW_ROUND - 1)) // ROW_ROUND) * ROW_ROUND, Mp)
    if pid_m * BLOCK_M >= wr:
        return
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < Mp
    n_mask = offs_n < N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for s in range(0, SPLIT_K):
        sc_ptrs = (sc_ptr + s * stride_sk + pid_e * stride_se
                   + offs_m[:, None] * stride_sm + offs_n[None, :] * stride_sn)
        acc += tl.load(sc_ptrs, mask=m_mask[:, None] & n_mask[None, :], other=0.0)
    out_ptrs = out_ptr + pid_e * stride_oe + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])


def launch_shipped(inp, out):
    a, as_, b, bs = inp["a_fp8"], inp["a_s"], inp["b_fp8"], inp["b_s"]
    mm = inp["masked_m"].to(torch.int32)
    E, Mp, N = out.shape
    Kc = a.shape[-1]
    grid = (E, triton.cdiv(Mp, 64), triton.cdiv(N, 128))
    SHIPPED[grid](a, b, out, as_, bs, mm, Mp, N, Kc,
                  a.stride(0), a.stride(1), a.stride(2),
                  b.stride(0), b.stride(1), b.stride(2),
                  out.stride(0), out.stride(1), out.stride(2),
                  as_.stride(0), as_.stride(1), as_.stride(2),
                  bs.stride(0), bs.stride(1), bs.stride(2),
                  BLOCK_M=64, BLOCK_N=128, BLOCK_K=SBK, ROW_ROUND=RB,
                  num_warps=4, num_stages=4)


def launch_partial(inp, sc, split_k, bm=64, bn=128, nw=4, nsg=4):
    a, as_, b, bs = inp["a_fp8"], inp["a_s"], inp["b_fp8"], inp["b_s"]
    mm = inp["masked_m"].to(torch.int32)
    E, Mp, N = inp["out"].shape
    Kc = a.shape[-1]
    grid = (E * split_k, triton.cdiv(Mp, bm), triton.cdiv(N, bn))
    _splitk_partial[grid](
        a, b, sc, as_, bs, mm, Mp, N, Kc,
        a.stride(0), a.stride(1), a.stride(2),
        b.stride(0), b.stride(1), b.stride(2),
        sc.stride(0), sc.stride(1), sc.stride(2), sc.stride(3),
        as_.stride(0), as_.stride(1), as_.stride(2),
        bs.stride(0), bs.stride(1), bs.stride(2),
        SPLIT_K=split_k, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=SBK, ROW_ROUND=RB,
        num_warps=nw, num_stages=nsg)


def launch_reduce(inp, out, sc, split_k, bm=64, bn=128, nw=4, nsg=2):
    mm = inp["masked_m"].to(torch.int32)
    E, Mp, N = out.shape
    grid = (E, triton.cdiv(Mp, bm), triton.cdiv(N, bn))
    _splitk_reduce[grid](
        sc, out, mm, Mp, N,
        sc.stride(0), sc.stride(1), sc.stride(2), sc.stride(3),
        out.stride(0), out.stride(1), out.stride(2),
        SPLIT_K=split_k, BLOCK_M=bm, BLOCK_N=bn, ROW_ROUND=RB,
        num_warps=nw, num_stages=nsg)


def launch_full(inp, out, sc, split_k):
    launch_partial(inp, sc, split_k)
    launch_reduce(inp, out, sc, split_k)


def check_full(inp, sc, split_k):
    out = inp["out"].clone()
    launch_full(inp, out, sc, split_k)
    torch.cuda.synchronize()
    orc = ORACLE(inp["a_fp8"], inp["a_s"], inp["b_fp8"], inp["b_s"], inp["out"].clone(), inp["masked_m"])
    return (out.float() - orc.float()).abs().max().item()


def time_us(fn, reps=60, wu=12):
    for _ in range(wu):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(reps):
        _FLUSH.zero_()
        s.record()
        fn()
        e.record()
        e.synchronize()
        ts.append(s.elapsed_time(e) * 1000)
    ts.sort()
    return ts[len(ts) // 2]


def main():
    inputs = {M: get_inputs(dict(resolve_axes(defn, {"M": M})), DEV) for M in (1024, 2048, 4096)}
    splits = (1, 2, 3, 4)
    print("Split-K PARTIAL-only latency (median us, cold-L2); reduction NOT included.")
    print(f"{'M':>5} | {'shipped':>8} | " + " ".join(f"SK={s:<2}" for s in splits))
    for M in (1024, 2048, 4096):
        inp = inputs[M]
        E, Mp, N = inp["out"].shape
        sh = time_us(lambda: launch_shipped(inp, inp["out"].clone()))
        cells = []
        for sk in splits:
            sc = torch.empty((sk, E, Mp, N), dtype=torch.float32, device=DEV)
            us = time_us(lambda sk=sk, sc=sc: launch_partial(inp, sc, sk))
            cells.append(f"{us:6.2f}")
        print(f"{M:>5} | {sh:8.2f} | " + " ".join(cells))
    print("\nNote: full split-K = partial + a reduction launch, so partial >= shipped falsifies it.")

    # Full pipeline (partial + reduce): correctness + latency vs shipped.
    print("\n=== full split-K pipeline (partial + reduce) ===")
    print(f"{'M':>5} | {'shipped':>8} | " + " ".join(f"SK={s:<2}" for s in (2, 3, 4)))
    for M in (1024, 2048, 4096):
        inp = inputs[M]
        E, Mp, N = inp["out"].shape
        sh = time_us(lambda: launch_shipped(inp, inp["out"].clone()))
        cells = []
        for sk in (2, 3, 4):
            sc = torch.empty((sk, E, Mp, N), dtype=torch.float32, device=DEV)
            ma = check_full(inp, sc, sk)
            us = time_us(lambda sk=sk, sc=sc: launch_full(inp, inp["out"].clone(), sc, sk))
            cells.append(f"{us:6.2f}({'ok' if ma <= 0.02 else 'BAD'})")
        print(f"{M:>5} | {sh:8.2f} | " + " ".join(cells))


if __name__ == "__main__":
    main()
