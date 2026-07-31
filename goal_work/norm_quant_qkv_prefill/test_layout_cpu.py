"""CPU-only tests for the parts that must agree with the harness by construction.

These are the pieces where a silent mismatch would look like a numerical bug
rather than a layout bug, so they are pinned against SGLang's own definitions
rather than against a hand-copied constant. No GPU required.

    .venv/bin/python -m pytest goal_work/norm_quant_qkv_prefill/test_layout_cpu.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def test_split_groups_matches_K_over_128():
    """The row tiling is DERIVED from K, never a restated shape."""
    from fused_nq import split_groups

    # GLM-5.2 hidden size 6144 -> 48 quant groups -> 32 + 16
    assert split_groups(48) == (32, 16)
    assert split_groups(32) == (32, 0)
    for kg, (a, b) in {16: (16, 0), 24: (16, 8), 48: (32, 16), 40: (32, 8)}.items():
        a2, b2 = split_groups(kg)
        assert (a2, b2) == (a, b)
        assert a2 + b2 == kg, "the split must cover every group exactly once"
        assert a2 & (a2 - 1) == 0 and a2 % 4 == 0
        if b2:
            assert b2 & (b2 - 1) == 0 and b2 % 4 == 0


def test_split_groups_rejects_undecomposable():
    from fused_nq import split_groups

    with pytest.raises(ValueError):
        split_groups(7)          # 4 + 2 + 1: not two 4-aligned powers of two


@pytest.mark.parametrize("M,K", [(1024, 6144), (2048, 6144), (4096, 6144),
                                 (16, 6144), (37, 6144)])
def test_scale_buffer_matches_sglang_layout(M, K):
    """make_scale_buffers must reproduce SGLang's ue8m0 column-major scale tensor
    exactly — shape, dtype AND strides. A stride mismatch here would be read by
    deep_gemm as a transposed scale and show up as a plausible-looking numeric
    error rather than as a layout error."""
    from fused_nq import make_scale_buffers
    from sglang.srt.layers.quantization.fp8_kernel import (
        create_per_token_group_quant_fp8_output_scale)

    want = create_per_token_group_quant_fp8_output_scale(
        x_shape=(M, K), device="cpu", group_size=128,
        column_major_scales=True, scale_tma_aligned=True, scale_ue8m0=True)
    _, got = make_scale_buffers(M, K, torch.device("cpu"))

    assert got.shape == want.shape, f"shape {got.shape} != {want.shape}"
    assert got.dtype == want.dtype, f"dtype {got.dtype} != {want.dtype}"
    assert got.stride() == want.stride(), f"stride {got.stride()} != {want.stride()}"


def test_scale_byte_index_matches_reference_formula():
    """The exponent byte for group g of token `row` must land where
    per_token_group_quant_8bit_v2.cuh puts it:

        (g/4) * scale_hidden_stride * 4  +  row * 4  +  (g % 4)

    with scale_hidden_stride the int32 stride between packed-group rows. The
    kernel computes exactly this expression, so check it against an independent
    walk of the tensor's own strides."""
    from fused_nq import make_scale_buffers

    M, K = 1024, 6144
    base, view = make_scale_buffers(M, K, torch.device("cpu"))
    stride = base.stride(0)                       # int32 elements per packed row
    n_groups = K // 128

    for row in (0, 1, 511, M - 1):
        for g in (0, 1, 3, 4, 47):
            assert g < n_groups
            byte_index = (g // 4) * (stride * 4) + row * 4 + (g % 4)
            # independent route: locate the int32 element via the VIEW's strides
            int32_index = row * view.stride(0) + (g // 4) * view.stride(1)
            assert byte_index == int32_index * 4 + (g % 4)


def test_ue8m0_exponent_encoding_roundtrip():
    """stored byte == e + 127 where e = ceil_log2(amax/448); and because the
    scale is a power of two, quantise/dequantise is exact on the mantissa."""
    import math

    for amax in (1e-10, 0.017, 1.0, 3.5, 448.0, 449.0, 1e4):
        t = amax / 448.0
        e_ref = math.ceil(math.log2(t))
        # the kernel's bit trick, in Python
        bits = torch.tensor([t], dtype=torch.float32).view(torch.int32).item() & 0xFFFFFFFF
        e_bits = ((bits >> 23) & 0xFF) - 127 + (1 if (bits & 0x7FFFFF) else 0)
        assert e_bits == e_ref, f"amax={amax}: {e_bits} != {e_ref}"
        assert 0 <= e_bits + 127 <= 255, "exponent byte must fit in ue8m0"
