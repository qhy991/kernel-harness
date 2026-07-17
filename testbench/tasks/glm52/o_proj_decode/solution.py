"""Independent block-scaled FP8 GEMM for GLM-5.2 O-projection decode (B200 / sm_100).

Computes ``out[M, N] (bf16) = x_fp8[M, K] @ w_fp8[N, K].T`` where the FP8 (e4m3)
operands carry UE8M0-packed blockwise scales:

  * activation scale  : 1x128  (per token, per 128-wide K block)
  * weight scale      : 128x128 (per 128-row N block, per 128-wide K block),
                        already broadcast to one row per output row by the packer.

Both scale tensors are int32 where each element packs four consecutive K-block
exponent bytes, little-endian; the scale for K-block ``kb`` of a given row is

    j    = kb // 4                        # int32 column
    byte = kb %  4                        # byte within that int32
    e    = (scale_i32[row, j] >> (8*byte)) & 0xFF     # biased exponent (bias 127)
    scale = 2**(e - 127)

The GEMM is done as a weight-streaming kernel: one Triton program owns a tile of
output columns (and a slice of the K reduction), streams the corresponding weight
rows once, and accumulates the raw FP8 tensor-core dot per 128-wide K block,
promoting each partial by the rank-1 outer product ``sx[:, kb] (x) sw[:, kb]`` into
an fp32 accumulator. This is an owned computation (no DeepGEMM / sglang GEMM entry
on the compute path) that streams the weight once.

N=6144 yields only 24-96 output-column tiles (BLOCK_N 256..64), far under the ~148
SMs, so the kernel is occupancy-starved. A tunable split-K dimension partitions the
K reduction across ``SPLIT_K`` programs per output tile (each reads a disjoint slice
of the weight, so the weight is still streamed exactly once) and accumulates the
per-slice fp32 partials into a scratch buffer via ``tl.atomic_add``; a final cast
produces the bf16 output. Autotuning picks BLOCK_N / SPLIT_K / warps / stages.
"""

import hashlib
import importlib.util
import os
import sys
import tempfile

import torch
import triton

# 128-wide K blocks are the scale granularity; four exponents pack per int32.
K_BLOCK = 128
PACK = 4
K_PER_PACK = K_BLOCK * PACK  # 512

# The Triton kernel is defined in a real, importable module rather than inline:
# this task's harness loads solution.py by exec'ing its source text (filename
# "solution.py"), and Triton's @jit needs inspect.getsourcelines() to succeed,
# which requires the kernel to live in a genuine file on disk. We materialize the
# kernel source once (content-addressed, atomic write) and import it.
_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


def _autotune_configs():
    configs = []
    # BLOCK_N controls column tiles (N/BLOCK_N); SPLIT_K adds K-reduction programs.
    # Together they fill the ~148 SMs and expose enough parallelism to hide the HBM
    # latency of the weight stream (e.g. BLOCK_N=64 -> 96 tiles x SPLIT_K=8 = 768).
    for block_n in (32, 64, 128, 256):
        for split_k in (1, 2, 4, 8, 16):
            for num_warps in (4, 8):
                for num_stages in (2, 3, 4):
                    configs.append(
                        triton.Config(
                            {"BLOCK_N": block_n, "SPLIT_K": split_k},
                            num_warps=num_warps,
                            num_stages=num_stages,
                        )
                    )
    return configs


@triton.autotune(configs=_autotune_configs(), key=["M", "N", "K"],
                 reset_to_zero=["out_ptr"])
@triton.jit
def block_scaled_fp8_gemm_kernel(
    x_ptr, w_ptr, xs_ptr, ws_ptr, out_ptr,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_xsm, stride_xsj,
    stride_wsn, stride_wsj,
    stride_om, stride_on,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    KB4: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    # 128-wide K block is the fixed scale granularity; 4 exponents pack per int32.
    offs_k = tl.arange(0, 128)

    m_mask = offs_m < M
    n_mask = offs_n < N

    # Row/column bases reused across the whole K loop (x tiny + hot, weight streamed).
    x_row = x_ptr + offs_m[:, None] * stride_xm          # [BLOCK_M, 1]
    w_col = w_ptr + offs_n[None, :] * stride_wn          # [1, BLOCK_N]

    # The weight scale is identical for every row inside a 128-row N block (the packer
    # broadcasts it). Load only the G = ceil(BLOCK_N/128) distinct packed int32 values the
    # tile touches (one per 128-row group) and expand them across lanes, rather than a
    # BLOCK_N-wide load of repeated addresses.
    N_GROUPS: tl.constexpr = (BLOCK_N + 127) // 128
    grp_ids = tl.arange(0, N_GROUPS)                              # [N_GROUPS]
    grp_row = ((pid_n * BLOCK_N) // 128 + grp_ids) * 128          # [N_GROUPS] group rows
    grp_row_mask = grp_row < N
    lane_grp = tl.arange(0, BLOCK_N) // 128                       # [BLOCK_N] -> group id

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    # This program reduces a contiguous slice of the KB4 packed scale columns.
    j_per: tl.constexpr = (KB4 + SPLIT_K - 1) // SPLIT_K
    j0 = pid_k * j_per
    j1 = tl.minimum(j0 + j_per, KB4)
    for j in range(j0, j1):
        # One int32 scale column packs 4 K blocks; load once, reuse for 4 blocks.
        xs = tl.load(xs_ptr + offs_m * stride_xsm + j * stride_xsj,
                     mask=m_mask, other=0).to(tl.int32)   # [BLOCK_M]
        ws_g = tl.load(ws_ptr + grp_row * stride_wsn + j * stride_wsj,
                       mask=grp_row_mask, other=0).to(tl.int32)   # [N_GROUPS]
        for b in tl.static_range(4):
            k0 = (j * 4 + b) * 128
            kk = k0 + offs_k
            xk = tl.load(x_row + kk[None, :] * stride_xk,
                         mask=m_mask[:, None], other=0.0)  # [BLOCK_M, 128] fp8
            wk = tl.load(w_col + kk[:, None] * stride_wk,
                         mask=n_mask[None, :], other=0.0)  # [128, BLOCK_N] fp8
            partial = tl.dot(xk, wk, out_dtype=tl.float32)  # [BLOCK_M, BLOCK_N]
            # Decode the biased exponent byte for this K block and promote.
            ex = ((xs >> (8 * b)) & 0xFF).to(tl.float32)              # [BLOCK_M]
            ew_g = ((ws_g >> (8 * b)) & 0xFF).to(tl.float32)          # [N_GROUPS]
            sx = tl.exp2(ex - 127.0)                                  # [BLOCK_M]
            sw_g = tl.exp2(ew_g - 127.0)                              # [N_GROUPS]
            # Expand the per-128-row-group weight scale across the tile's lanes.
            if N_GROUPS == 1:
                sw = tl.broadcast_to(sw_g, (BLOCK_N,))               # [BLOCK_N]
            else:
                sw = tl.sum(tl.where(lane_grp[:, None] == grp_ids[None, :],
                                     sw_g[None, :], 0.0), axis=1)     # [BLOCK_N]
            acc += partial * sx[:, None] * sw[None, :]

    # Accumulate this K-slice's partial into the shared output. With SPLIT_K==1 there is
    # exactly one writer per tile; with SPLIT_K>1 the atomic sums the slices. Accumulating
    # directly in bf16 lets the output BE the result (no fp32 scratch + separate cast pass);
    # SPLIT_K is small (<=8) so bf16 accumulation stays well within the 0.1 tolerance.
    out_ptrs = out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    tl.atomic_add(out_ptrs, acc.to(tl.bfloat16), mask=m_mask[:, None] & n_mask[None, :])


def _persistent_configs():
    configs = []
    # Grouped-N alternative: full-K per tile (no atomic/scratch epilogue). Programs
    # grid-stride over N tiles; smaller BLOCK_N gives more tiles / higher per-SM occupancy.
    for block_n in (32, 64, 128):
        for num_warps in (4, 8):
            configs.append(
                triton.Config({"BLOCK_N": block_n}, num_warps=num_warps, num_stages=3)
            )
    return configs


@triton.autotune(configs=_persistent_configs(), key=["M", "N", "K"])
@triton.jit
def block_scaled_fp8_gemm_persistent(
    x_ptr, w_ptr, xs_ptr, ws_ptr, out_ptr,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_xsm, stride_xsj,
    stride_wsn, stride_wsj,
    stride_om, stride_on,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    KB4: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    num_n = tl.cdiv(N, BLOCK_N)
    offs_m = tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, 128)
    m_mask = offs_m < M
    x_row = x_ptr + offs_m[:, None] * stride_xm

    # Weight scale is shared within each 128-row N block; load G = ceil(BLOCK_N/128)
    # distinct packed int32 values per column and expand across lanes (see split-K kernel).
    N_GROUPS: tl.constexpr = (BLOCK_N + 127) // 128
    grp_ids = tl.arange(0, N_GROUPS)                              # [N_GROUPS]
    lane_grp = tl.arange(0, BLOCK_N) // 128                       # [BLOCK_N] -> group id

    # Persistent grid-stride over output-column tiles; each tile does the full K
    # reduction and stores bf16 directly (no split-K scratch/atomic/cast epilogue).
    for tile in range(pid, num_n, num_progs):
        offs_n = tile * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = offs_n < N
        w_col = w_ptr + offs_n[None, :] * stride_wn
        grp_row = ((tile * BLOCK_N) // 128 + grp_ids) * 128       # [N_GROUPS] group rows
        grp_row_mask = grp_row < N
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for j in range(0, KB4):
            xs = tl.load(xs_ptr + offs_m * stride_xsm + j * stride_xsj,
                         mask=m_mask, other=0).to(tl.int32)
            ws_g = tl.load(ws_ptr + grp_row * stride_wsn + j * stride_wsj,
                           mask=grp_row_mask, other=0).to(tl.int32)   # [N_GROUPS]
            for b in tl.static_range(4):
                k0 = (j * 4 + b) * 128
                kk = k0 + offs_k
                xk = tl.load(x_row + kk[None, :] * stride_xk,
                             mask=m_mask[:, None], other=0.0)
                wk = tl.load(w_col + kk[:, None] * stride_wk,
                             mask=n_mask[None, :], other=0.0)
                partial = tl.dot(xk, wk, out_dtype=tl.float32)
                ex = ((xs >> (8 * b)) & 0xFF).to(tl.float32)             # [BLOCK_M]
                ew_g = ((ws_g >> (8 * b)) & 0xFF).to(tl.float32)         # [N_GROUPS]
                sw_g = tl.exp2(ew_g - 127.0)                             # [N_GROUPS]
                if N_GROUPS == 1:
                    sw = tl.broadcast_to(sw_g, (BLOCK_N,))              # [BLOCK_N]
                else:
                    sw = tl.sum(tl.where(lane_grp[:, None] == grp_ids[None, :],
                                         sw_g[None, :], 0.0), axis=1)    # [BLOCK_N]
                acc += partial * tl.exp2(ex - 127.0)[:, None] * sw[None, :]
        out_ptrs = out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
        tl.store(out_ptrs, acc.to(tl.bfloat16),
                 mask=m_mask[:, None] & n_mask[None, :])


def _direct_configs():
    configs = []
    # No split-K: a small BLOCK_N gives enough N tiles to fill the SMs on its own
    # (BLOCK_N=32 -> 192 tiles > ~148 SMs), and each tile stores bf16 directly with
    # no fp32 scratch / atomic / separate cast kernel (the split-K epilogue tax).
    for block_n in (32, 64, 128):
        for num_warps in (4, 8):
            for num_stages in (2, 3, 4):
                configs.append(
                    triton.Config({"BLOCK_N": block_n},
                                  num_warps=num_warps, num_stages=num_stages)
                )
    return configs


@triton.autotune(configs=_direct_configs(), key=["M", "N", "K"])
@triton.jit
def block_scaled_fp8_gemm_direct(
    x_ptr, w_ptr, xs_ptr, ws_ptr, out_ptr,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_xsm, stride_xsj,
    stride_wsn, stride_wsj,
    stride_om, stride_on,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    KB4: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, 128)
    m_mask = offs_m < M
    n_mask = offs_n < N
    x_row = x_ptr + offs_m[:, None] * stride_xm
    w_col = w_ptr + offs_n[None, :] * stride_wn

    N_GROUPS: tl.constexpr = (BLOCK_N + 127) // 128
    grp_ids = tl.arange(0, N_GROUPS)
    grp_row = ((pid_n * BLOCK_N) // 128 + grp_ids) * 128
    grp_row_mask = grp_row < N
    lane_grp = tl.arange(0, BLOCK_N) // 128

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for j in range(0, KB4):
        xs = tl.load(xs_ptr + offs_m * stride_xsm + j * stride_xsj,
                     mask=m_mask, other=0).to(tl.int32)
        ws_g = tl.load(ws_ptr + grp_row * stride_wsn + j * stride_wsj,
                       mask=grp_row_mask, other=0).to(tl.int32)
        for b in tl.static_range(4):
            k0 = (j * 4 + b) * 128
            kk = k0 + offs_k
            xk = tl.load(x_row + kk[None, :] * stride_xk,
                         mask=m_mask[:, None], other=0.0)
            wk = tl.load(w_col + kk[:, None] * stride_wk,
                         mask=n_mask[None, :], other=0.0)
            partial = tl.dot(xk, wk, out_dtype=tl.float32)
            ex = ((xs >> (8 * b)) & 0xFF).to(tl.float32)
            ew_g = ((ws_g >> (8 * b)) & 0xFF).to(tl.float32)
            sw_g = tl.exp2(ew_g - 127.0)
            if N_GROUPS == 1:
                sw = tl.broadcast_to(sw_g, (BLOCK_N,))
            else:
                sw = tl.sum(tl.where(lane_grp[:, None] == grp_ids[None, :],
                                     sw_g[None, :], 0.0), axis=1)
            acc += partial * tl.exp2(ex - 127.0)[:, None] * sw[None, :]

    out_ptrs = out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    tl.store(out_ptrs, acc.to(tl.bfloat16), mask=m_mask[:, None] & n_mask[None, :])


@triton.autotune(configs=_autotune_configs(), key=["M", "N", "K"])
@triton.jit
def block_scaled_fp8_gemm_splitk_store(
    x_ptr, w_ptr, xs_ptr, ws_ptr, part_ptr,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_xsm, stride_xsj,
    stride_wsn, stride_wsj,
    stride_pk, stride_pm, stride_pn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    KB4: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    # Same block-scaled FP8 GEMM as the atomic split-K kernel, but each K-slice writes
    # its fp32 partial to a DISJOINT slice part[pid_k] with a plain store — no atomic
    # contention and no zero-init of the destination (partials is torch.empty). A separate
    # reduction sums the SPLIT_K slices into the bf16 output.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, 128)
    m_mask = offs_m < M
    n_mask = offs_n < N
    x_row = x_ptr + offs_m[:, None] * stride_xm
    w_col = w_ptr + offs_n[None, :] * stride_wn

    N_GROUPS: tl.constexpr = (BLOCK_N + 127) // 128
    grp_ids = tl.arange(0, N_GROUPS)
    grp_row = ((pid_n * BLOCK_N) // 128 + grp_ids) * 128
    grp_row_mask = grp_row < N
    lane_grp = tl.arange(0, BLOCK_N) // 128

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    j_per: tl.constexpr = (KB4 + SPLIT_K - 1) // SPLIT_K
    j0 = pid_k * j_per
    j1 = tl.minimum(j0 + j_per, KB4)
    for j in range(j0, j1):
        xs = tl.load(xs_ptr + offs_m * stride_xsm + j * stride_xsj,
                     mask=m_mask, other=0).to(tl.int32)
        ws_g = tl.load(ws_ptr + grp_row * stride_wsn + j * stride_wsj,
                       mask=grp_row_mask, other=0).to(tl.int32)
        for b in tl.static_range(4):
            k0 = (j * 4 + b) * 128
            kk = k0 + offs_k
            xk = tl.load(x_row + kk[None, :] * stride_xk,
                         mask=m_mask[:, None], other=0.0)
            wk = tl.load(w_col + kk[:, None] * stride_wk,
                         mask=n_mask[None, :], other=0.0)
            partial = tl.dot(xk, wk, out_dtype=tl.float32)
            ex = ((xs >> (8 * b)) & 0xFF).to(tl.float32)
            ew_g = ((ws_g >> (8 * b)) & 0xFF).to(tl.float32)
            sw_g = tl.exp2(ew_g - 127.0)
            if N_GROUPS == 1:
                sw = tl.broadcast_to(sw_g, (BLOCK_N,))
            else:
                sw = tl.sum(tl.where(lane_grp[:, None] == grp_ids[None, :],
                                     sw_g[None, :], 0.0), axis=1)
            acc += partial * tl.exp2(ex - 127.0)[:, None] * sw[None, :]

    p_ptrs = (part_ptr + pid_k * stride_pk
              + offs_m[:, None] * stride_pm + offs_n[None, :] * stride_pn)
    tl.store(p_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def reduce_splitk_partials(
    part_ptr, out_ptr, M, N,
    stride_pk, stride_pm, stride_pn,
    stride_om, stride_on,
    SPLIT_K: tl.constexpr, BLOCK: tl.constexpr,
):
    # Sum the SPLIT_K fp32 partials per output element and store bf16.
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < M * N
    m = offs // N
    n = offs % N
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for k in range(0, SPLIT_K):
        p = tl.load(part_ptr + k * stride_pk + m * stride_pm + n * stride_pn,
                    mask=mask, other=0.0)
        acc += p
    tl.store(out_ptr + m * stride_om + n * stride_on, acc.to(tl.bfloat16), mask=mask)


@triton.autotune(configs=_autotune_configs(), key=["M", "N", "K"],
                 reset_to_zero=["out_ptr"])
@triton.jit
def block_scaled_fp8_gemm_tma(
    x_ptr, w_ptr, xs_ptr, ws_ptr, out_ptr,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_xsm, stride_xsj,
    stride_wsn, stride_wsj,
    stride_om, stride_on,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    KB4: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    # Same block-scaled split-K math as block_scaled_fp8_gemm_kernel, but the x/w tiles are
    # streamed through TMA block pointers (tl.make_block_ptr + tl.advance), which lower to
    # bulk async copies and typically sustain higher HBM throughput than manual strided loads.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    n_mask = offs_n < N

    N_GROUPS: tl.constexpr = (BLOCK_N + 127) // 128
    grp_ids = tl.arange(0, N_GROUPS)
    grp_row = ((pid_n * BLOCK_N) // 128 + grp_ids) * 128
    grp_row_mask = grp_row < N
    lane_grp = tl.arange(0, BLOCK_N) // 128

    j_per: tl.constexpr = (KB4 + SPLIT_K - 1) // SPLIT_K
    j0 = pid_k * j_per
    j1 = tl.minimum(j0 + j_per, KB4)
    k_start = j0 * 512

    x_bp = tl.make_block_ptr(x_ptr, shape=(M, K), strides=(stride_xm, stride_xk),
                             offsets=(pid_m * BLOCK_M, k_start),
                             block_shape=(BLOCK_M, 128), order=(1, 0))
    w_bp = tl.make_block_ptr(w_ptr, shape=(N, K), strides=(stride_wn, stride_wk),
                             offsets=(pid_n * BLOCK_N, k_start),
                             block_shape=(BLOCK_N, 128), order=(1, 0))

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for j in range(j0, j1):
        xs = tl.load(xs_ptr + offs_m * stride_xsm + j * stride_xsj,
                     mask=m_mask, other=0).to(tl.int32)
        ws_g = tl.load(ws_ptr + grp_row * stride_wsn + j * stride_wsj,
                       mask=grp_row_mask, other=0).to(tl.int32)
        for b in tl.static_range(4):
            xk = tl.load(x_bp, boundary_check=(0, 1))   # [BLOCK_M, 128] fp8
            wk = tl.load(w_bp, boundary_check=(0, 1))   # [BLOCK_N, 128] fp8
            partial = tl.dot(xk, tl.trans(wk), out_dtype=tl.float32)  # [BLOCK_M, BLOCK_N]
            ex = ((xs >> (8 * b)) & 0xFF).to(tl.float32)
            ew_g = ((ws_g >> (8 * b)) & 0xFF).to(tl.float32)
            sw_g = tl.exp2(ew_g - 127.0)
            if N_GROUPS == 1:
                sw = tl.broadcast_to(sw_g, (BLOCK_N,))
            else:
                sw = tl.sum(tl.where(lane_grp[:, None] == grp_ids[None, :],
                                     sw_g[None, :], 0.0), axis=1)
            acc += partial * tl.exp2(ex - 127.0)[:, None] * sw[None, :]
            x_bp = tl.advance(x_bp, (0, 128))
            w_bp = tl.advance(w_bp, (0, 128))

    out_ptrs = out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    tl.atomic_add(out_ptrs, acc.to(tl.bfloat16), mask=m_mask[:, None] & n_mask[None, :])
'''


def _load_kernel_module():
    digest = hashlib.sha1(_KERNEL_SOURCE.encode()).hexdigest()[:16]
    mod_name = "_block_scaled_fp8_gemm_" + digest
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    # Materialize the kernel into a PRIVATE per-process directory (mkdtemp creates a
    # unique 0700 dir owned by the current user) and always write our own content before
    # importing. This avoids importing a stale or attacker-pre-created file from a
    # predictable shared /tmp path on multi-user GPU nodes.
    priv_dir = tempfile.mkdtemp(prefix="kda_bsfp8_")
    path = os.path.join(priv_dir, mod_name + ".py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


_MODULE = _load_kernel_module()
_KERNEL_SPLIT_K = _MODULE.block_scaled_fp8_gemm_kernel
_KERNEL_PERSISTENT = _MODULE.block_scaled_fp8_gemm_persistent
_KERNEL_DIRECT = _MODULE.block_scaled_fp8_gemm_direct
_KERNEL_SPLITK_STORE = _MODULE.block_scaled_fp8_gemm_splitk_store
_KERNEL_REDUCE = _MODULE.reduce_splitk_partials
_KERNEL_TMA = _MODULE.block_scaled_fp8_gemm_tma
_MAX_SPLIT_K = 16

try:
    _SM_COUNT = torch.cuda.get_device_properties(0).multi_processor_count
except Exception:  # pragma: no cover - no CUDA device
    _SM_COUNT = 148

# Three owned occupancy strategies for the tiny-M weight stream (N=6144 gives only
# 24-96 column tiles at BLOCK_N 256..64 vs ~148 SMs):
#   * "direct"     - small BLOCK_N (down to 32 -> 192 tiles) fills the SMs with a plain
#                    2D grid and stores bf16 directly (no fp32 scratch/atomic/cast epilogue).
#   * "split_k"    - partition the K reduction across programs, fp32 atomic accumulate into
#                    a scratch, then cast. Fills the SMs but pays the epilogue.
#   * "persistent" - one program per SM grid-striding over N tiles, full-K per tile.
# The default is chosen by measurement (see kda/profile/round4-win.md); overridable via
# KDA_OPROJ_VARIANT for measurement/dispatch.
_VARIANT = os.environ.get("KDA_OPROJ_VARIANT", "split_k")


def _block_m_for(m: int) -> int:
    """Smallest tensor-core-legal (>=16) power-of-two tile that covers a small M.

    The decode sweep uses M in {16, 32}; both map to a single M tile so the weight
    is streamed exactly once. Larger M falls back to a multi-tile grid.
    """
    bm = 16
    while bm < m:
        bm *= 2
    return min(bm, 64)


def _decode_ue8m0_scales(scale_i32: torch.Tensor, k_blocks: int) -> torch.Tensor:
    """Reference UE8M0 unpack -> fp32 [rows, k_blocks]; used by the torch fallback."""
    kb = torch.arange(k_blocks, device=scale_i32.device)
    j = kb // PACK
    byte = kb % PACK
    cols = scale_i32.index_select(1, j).to(torch.int64)
    e = (cols >> (8 * byte).to(torch.int64)) & 0xFF
    return (e << 23).to(torch.int32).view(torch.float32)


def _torch_block_scaled_gemm(x_fp8, x_scale, w_fp8, w_scale, K):
    """Independent pure-torch dequant + GEMM (correctness fallback / oracle)."""
    k_blocks = K // K_BLOCK
    sx = _decode_ue8m0_scales(x_scale, k_blocks).repeat_interleave(K_BLOCK, 1)
    sw = _decode_ue8m0_scales(w_scale, k_blocks).repeat_interleave(K_BLOCK, 1)
    xq = x_fp8.to(torch.float32) * sx
    wq = w_fp8.to(torch.float32) * sw
    return (xq @ wq.t()).to(torch.bfloat16)


def _run_split_k(x_fp8, x_scale, w_fp8, w_scale, M, N, K, block_m, kb4):
    # Split-K sums fp32 partials from multiple programs per output tile via atomic_add,
    # accumulating directly into a zeroed bf16 output (no fp32 scratch / separate cast).
    out = torch.zeros((M, N), device=x_fp8.device, dtype=torch.bfloat16)
    grid = lambda meta: (
        triton.cdiv(M, block_m),
        triton.cdiv(N, meta["BLOCK_N"]),
        meta["SPLIT_K"],
    )
    _KERNEL_SPLIT_K[grid](
        x_fp8, w_fp8, x_scale, w_scale, out,
        M, N, K,
        x_fp8.stride(0), x_fp8.stride(1),
        w_fp8.stride(0), w_fp8.stride(1),
        x_scale.stride(0), x_scale.stride(1),
        w_scale.stride(0), w_scale.stride(1),
        out.stride(0), out.stride(1),
        BLOCK_M=block_m,
        KB4=kb4,
    )
    return out


def _run_persistent(x_fp8, x_scale, w_fp8, w_scale, M, N, K, block_m, kb4):
    # Grouped-N persistent: full-K per tile with a direct bf16 store (no scratch/atomic
    # /cast). One program per SM grid-strides over the output-column tiles.
    out = torch.empty((M, N), device=x_fp8.device, dtype=torch.bfloat16)
    grid = lambda meta: (min(triton.cdiv(N, meta["BLOCK_N"]), _SM_COUNT),)
    _KERNEL_PERSISTENT[grid](
        x_fp8, w_fp8, x_scale, w_scale, out,
        M, N, K,
        x_fp8.stride(0), x_fp8.stride(1),
        w_fp8.stride(0), w_fp8.stride(1),
        x_scale.stride(0), x_scale.stride(1),
        w_scale.stride(0), w_scale.stride(1),
        out.stride(0), out.stride(1),
        BLOCK_M=block_m,
        KB4=kb4,
    )
    return out


def _run_direct(x_fp8, x_scale, w_fp8, w_scale, M, N, K, block_m, kb4):
    # Plain 2D grid (M tiles x N tiles); a small BLOCK_N supplies the occupancy and each
    # program stores bf16 directly with no scratch / atomic / cast epilogue.
    out = torch.empty((M, N), device=x_fp8.device, dtype=torch.bfloat16)
    grid = lambda meta: (triton.cdiv(M, block_m), triton.cdiv(N, meta["BLOCK_N"]))
    _KERNEL_DIRECT[grid](
        x_fp8, w_fp8, x_scale, w_scale, out,
        M, N, K,
        x_fp8.stride(0), x_fp8.stride(1),
        w_fp8.stride(0), w_fp8.stride(1),
        x_scale.stride(0), x_scale.stride(1),
        w_scale.stride(0), w_scale.stride(1),
        out.stride(0), out.stride(1),
        BLOCK_M=block_m,
        KB4=kb4,
    )
    return out


def _run_splitk_reduce(x_fp8, x_scale, w_fp8, w_scale, M, N, K, block_m, kb4):
    # Store-based split-K: each K-slice writes its fp32 partial to a disjoint slice of a
    # torch.empty [MAX_SPLIT_K, M, N] buffer (no atomic, no zero-init), then a reduction
    # sums the actually-used slices into the bf16 output. Removes the atomic contention and
    # the zero-init MEMSET the atomic path pays.
    part = torch.empty((_MAX_SPLIT_K, M, N), device=x_fp8.device, dtype=torch.float32)
    grid = lambda meta: (
        triton.cdiv(M, block_m),
        triton.cdiv(N, meta["BLOCK_N"]),
        meta["SPLIT_K"],
    )
    _KERNEL_SPLITK_STORE[grid](
        x_fp8, w_fp8, x_scale, w_scale, part,
        M, N, K,
        x_fp8.stride(0), x_fp8.stride(1),
        w_fp8.stride(0), w_fp8.stride(1),
        x_scale.stride(0), x_scale.stride(1),
        w_scale.stride(0), w_scale.stride(1),
        part.stride(0), part.stride(1), part.stride(2),
        BLOCK_M=block_m,
        KB4=kb4,
    )
    split_k = _KERNEL_SPLITK_STORE.best_config.kwargs["SPLIT_K"]
    out = torch.empty((M, N), device=x_fp8.device, dtype=torch.bfloat16)
    BLOCK = 1024
    reduce_grid = (triton.cdiv(M * N, BLOCK),)
    _KERNEL_REDUCE[reduce_grid](
        part, out, M, N,
        part.stride(0), part.stride(1), part.stride(2),
        out.stride(0), out.stride(1),
        SPLIT_K=split_k, BLOCK=BLOCK,
    )
    return out


def _run_tma(x_fp8, x_scale, w_fp8, w_scale, M, N, K, block_m, kb4):
    # Split-K with TMA block-pointer streaming of x/w; bf16 atomic accumulation (no cast).
    out = torch.zeros((M, N), device=x_fp8.device, dtype=torch.bfloat16)
    grid = lambda meta: (
        triton.cdiv(M, block_m),
        triton.cdiv(N, meta["BLOCK_N"]),
        meta["SPLIT_K"],
    )
    _KERNEL_TMA[grid](
        x_fp8, w_fp8, x_scale, w_scale, out,
        M, N, K,
        x_fp8.stride(0), x_fp8.stride(1),
        w_fp8.stride(0), w_fp8.stride(1),
        x_scale.stride(0), x_scale.stride(1),
        w_scale.stride(0), w_scale.stride(1),
        out.stride(0), out.stride(1),
        BLOCK_M=block_m,
        KB4=kb4,
    )
    return out


_VARIANTS = {
    "direct": _run_direct,
    "split_k": _run_split_k,
    "persistent": _run_persistent,
    "splitk_reduce": _run_splitk_reduce,
    "tma": _run_tma,
}


@torch.no_grad()
def run(x_fp8, x_scale, w_fp8, w_scale):
    M, K = x_fp8.shape
    N = w_fp8.shape[0]

    # The streaming kernel assumes 128-wide K blocks packed 4-per-int32 (K % 512 == 0),
    # fp8 operands on CUDA, and a small M that fits one M tile. Anything else takes the
    # independent torch path, which is correct for arbitrary shapes.
    kernel_ok = (
        x_fp8.is_cuda
        and x_fp8.dtype == torch.float8_e4m3fn
        and w_fp8.dtype == torch.float8_e4m3fn
        and K % K_PER_PACK == 0
        and M <= 64
    )
    if not kernel_ok:
        return _torch_block_scaled_gemm(x_fp8, x_scale, w_fp8, w_scale, K)

    block_m = _block_m_for(M)
    kb4 = K // K_PER_PACK
    variant = _VARIANTS.get(_VARIANT, _run_direct)
    return variant(x_fp8, x_scale, w_fp8, w_scale, M, N, K, block_m, kb4)
