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
output columns, streams the corresponding weight rows once, and accumulates the
raw FP8 tensor-core dot per 128-wide K block, promoting each partial by the
rank-1 outer product ``sx[:, kb] (x) sw[:, kb]`` into an fp32 accumulator before
casting to bf16. This is an owned computation (no DeepGEMM / sglang GEMM entry on
the compute path) that streams the weight once and can be tuned toward the HBM
bandwidth roofline.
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
    # N=6144 only yields 24/48 column tiles at BLOCK_N=256/128, under-filling the
    # ~148 SMs; smaller BLOCK_N trades tile size for more resident programs.
    for block_n in (64, 128, 256):
        for num_warps in (2, 4, 8):
            for num_stages in (2, 3, 4):
                configs.append(
                    triton.Config(
                        {"BLOCK_N": block_n},
                        num_warps=num_warps,
                        num_stages=num_stages,
                    )
                )
    return configs


@triton.autotune(configs=_autotune_configs(), key=["M", "N", "K"])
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
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    # 128-wide K block is the fixed scale granularity; 4 exponents pack per int32.
    offs_k = tl.arange(0, 128)

    m_mask = offs_m < M
    n_mask = offs_n < N

    # Row/column bases reused across the whole K loop (x tiny + hot, weight streamed).
    x_row = x_ptr + offs_m[:, None] * stride_xm          # [BLOCK_M, 1]
    w_col = w_ptr + offs_n[None, :] * stride_wn          # [1, BLOCK_N]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for j in range(0, KB4):
        # One int32 scale column packs 4 K blocks; load once, reuse for 4 blocks.
        xs = tl.load(xs_ptr + offs_m * stride_xsm + j * stride_xsj,
                     mask=m_mask, other=0).to(tl.int32)   # [BLOCK_M]
        ws = tl.load(ws_ptr + offs_n * stride_wsn + j * stride_wsj,
                     mask=n_mask, other=0).to(tl.int32)   # [BLOCK_N]
        for b in tl.static_range(4):
            k0 = (j * 4 + b) * 128
            kk = k0 + offs_k
            xk = tl.load(x_row + kk[None, :] * stride_xk,
                         mask=m_mask[:, None], other=0.0)  # [BLOCK_M, 128] fp8
            wk = tl.load(w_col + kk[:, None] * stride_wk,
                         mask=n_mask[None, :], other=0.0)  # [128, BLOCK_N] fp8
            partial = tl.dot(xk, wk, out_dtype=tl.float32)  # [BLOCK_M, BLOCK_N]
            # Decode the biased exponent byte for this K block and promote.
            ex = ((xs >> (8 * b)) & 0xFF).to(tl.float32)
            ew = ((ws >> (8 * b)) & 0xFF).to(tl.float32)
            sx = tl.exp2(ex - 127.0)                        # [BLOCK_M]
            sw = tl.exp2(ew - 127.0)                        # [BLOCK_N]
            acc += partial * sx[:, None] * sw[None, :]

    out = acc.to(tl.bfloat16)
    out_ptrs = out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    tl.store(out_ptrs, out, mask=m_mask[:, None] & n_mask[None, :])
'''


def _load_kernel_module():
    digest = hashlib.sha1(_KERNEL_SOURCE.encode()).hexdigest()[:16]
    mod_name = "_block_scaled_fp8_gemm_" + digest
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    path = os.path.join(tempfile.gettempdir(), mod_name + ".py")
    if not os.path.exists(path):
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w") as f:
            f.write(_KERNEL_SOURCE)
        os.replace(tmp, path)  # atomic; safe under concurrent driver subprocesses
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


_KERNEL = _load_kernel_module().block_scaled_fp8_gemm_kernel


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

    out = torch.empty((M, N), device=x_fp8.device, dtype=torch.bfloat16)
    block_m = _block_m_for(M)
    kb4 = K // K_PER_PACK

    grid = lambda meta: (triton.cdiv(M, block_m), triton.cdiv(N, meta["BLOCK_N"]))
    _KERNEL[grid](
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
