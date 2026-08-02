"""Fused GLM-5.2 BF16 V-apply BMM epilogue and o_proj quant producer."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_HEADS = 64
_K = 512
_N = 256
_GROUP = 128
_HIDDEN = _HEADS * _N


@triton.jit
def _v_apply_quant_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    scale_bytes_ptr,
    stride_a_h: tl.constexpr,
    stride_a_m: tl.constexpr,
    stride_a_k: tl.constexpr,
    stride_b_h: tl.constexpr,
    stride_b_k: tl.constexpr,
    stride_b_n: tl.constexpr,
    rows: tl.constexpr,
    aligned_rows: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    group_id = tl.program_id(0)
    head_id = group_id // 2
    half_id = group_id % 2
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = half_id * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_start in tl.static_range(0, 512, BLOCK_K):
        offs_k = k_start + tl.arange(0, BLOCK_K)
        a = tl.load(
            a_ptr
            + head_id * stride_a_h
            + offs_m[:, None] * stride_a_m
            + offs_k[None, :] * stride_a_k,
            mask=offs_m[:, None] < rows,
            other=0.0,
        )
        b = tl.load(
            b_ptr
            + head_id * stride_b_h
            + offs_k[:, None] * stride_b_k
            + offs_n[None, :] * stride_b_n
        )
        acc = tl.dot(a, b, acc)

    rounded = acc.to(tl.bfloat16).to(tl.float32)
    magnitudes = tl.abs(rounded)
    magnitudes = tl.where(rounded == rounded, magnitudes, 0.0)
    absmax = tl.maximum(tl.max(magnitudes, axis=1), 1.0e-10)
    raw_scale = absmax / 448.0
    raw_bits = raw_scale.to(tl.int32, bitcast=True)
    exponent = (raw_bits >> 23) & 0xFF
    exponent += (raw_bits & 0x7FFFFF) != 0
    scale_bits = exponent << 23
    scale = scale_bits.to(tl.float32, bitcast=True)
    quantized = tl.clamp(
        rounded / scale[:, None], -448.0, 448.0
    ).to(tl.float8e4nv)

    flat_col = group_id * 128 + tl.arange(0, BLOCK_N)
    tl.store(
        out_ptr + offs_m[:, None] * 16384 + flat_col[None, :],
        quantized,
        mask=offs_m[:, None] < rows,
    )
    byte_offset = (
        ((group_id // 4) * aligned_rows + offs_m) * 4 + group_id % 4
    )
    tl.store(
        scale_bytes_ptr + byte_offset,
        exponent.to(tl.uint8),
        mask=offs_m < rows,
    )


def _ceil_align(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _validate(a_bf16, b_bf16):
    rows = a_bf16.shape[1] if a_bf16.ndim == 3 else 0
    if not (
        a_bf16.is_cuda
        and a_bf16.dtype is torch.bfloat16
        and a_bf16.shape == (_HEADS, rows, _K)
        and 0 < rows <= 16
        and a_bf16.stride() == (_K, _HEADS * _K, 1)
    ):
        raise ValueError(
            "a_bf16 must be production BF16 [64,M<=16,512], stride (512,32768,1)"
        )
    if not (
        b_bf16.is_cuda
        and b_bf16.device == a_bf16.device
        and b_bf16.dtype is torch.bfloat16
        and b_bf16.shape == (_HEADS, _K, _N)
        and b_bf16.stride() == (_K * _N, 1, _K)
    ):
        raise ValueError(
            "b_bf16 must be the production K-major BF16 [64,512,256] view"
        )
    return rows


def fused_v_apply_quant_into(
    a_bf16: torch.Tensor,
    b_bf16: torch.Tensor,
    values: torch.Tensor,
    scale_storage: torch.Tensor,
    *,
    block_k: int = 128,
    num_warps: int = 8,
    num_stages: int = 2,
):
    rows = _validate(a_bf16, b_bf16)
    aligned_rows = _ceil_align(rows, 4)
    if not (
        values.is_cuda
        and values.device == a_bf16.device
        and values.dtype is torch.float8_e4m3fn
        and values.shape == (rows, _HIDDEN)
        and values.is_contiguous()
    ):
        raise ValueError("values must be contiguous FP8 [M,16384]")
    if not (
        scale_storage.is_cuda
        and scale_storage.device == a_bf16.device
        and scale_storage.dtype is torch.int32
        and scale_storage.shape == (32, aligned_rows)
        and scale_storage.is_contiguous()
    ):
        raise ValueError("scale_storage must be contiguous int32 [32,align4(M)]")
    if block_k not in (32, 64, 128):
        raise ValueError("block_k must be one of 32, 64, or 128")
    if num_warps not in (4, 8):
        raise ValueError("num_warps must be 4 or 8")
    if num_stages not in (2, 3, 4):
        raise ValueError("num_stages must be 2, 3, or 4")

    _v_apply_quant_kernel[(_HEADS * 2,)](
        a_bf16,
        b_bf16,
        values,
        scale_storage.view(torch.uint8),
        stride_a_h=a_bf16.stride(0),
        stride_a_m=a_bf16.stride(1),
        stride_a_k=a_bf16.stride(2),
        stride_b_h=b_bf16.stride(0),
        stride_b_k=b_bf16.stride(1),
        stride_b_n=b_bf16.stride(2),
        rows=rows,
        aligned_rows=aligned_rows,
        BLOCK_M=16,
        BLOCK_N=128,
        BLOCK_K=block_k,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return values, scale_storage.transpose(-1, -2)[:rows, :]


def fused_v_apply_quant(
    a_bf16: torch.Tensor,
    b_bf16: torch.Tensor,
    *,
    block_k: int = 128,
    num_warps: int = 8,
    num_stages: int = 2,
):
    rows = _validate(a_bf16, b_bf16)
    values = torch.empty(
        (rows, _HIDDEN), device=a_bf16.device, dtype=torch.float8_e4m3fn
    )
    scale_storage = torch.empty(
        (32, _ceil_align(rows, 4)), device=a_bf16.device, dtype=torch.int32
    )
    return fused_v_apply_quant_into(
        a_bf16,
        b_bf16,
        values,
        scale_storage,
        block_k=block_k,
        num_warps=num_warps,
        num_stages=num_stages,
    )


def run(inputs: dict):
    harness_region = "A_bf16" in inputs
    a = inputs["A_bf16"] if harness_region else inputs["a_bf16"]
    b = inputs["B_bf16"] if harness_region else inputs["b_bf16"]
    values, scales = fused_v_apply_quant(a, b)
    if harness_region:
        import deep_gemm

        out = inputs["out"]
        deep_gemm.fp8_gemm_nt(
            (values, scales),
            (inputs["w_fp8"], inputs["w_scale"]),
            out,
            compiled_dims=inputs["compiled_dims"],
        )
        if inputs["expose_quant_abi"]:
            return out, values, scales
        return (out,)
    return values, scales
