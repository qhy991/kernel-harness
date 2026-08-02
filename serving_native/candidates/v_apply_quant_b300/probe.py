"""Correctness and eager event timing for the real BF16 V-apply fusion."""

from __future__ import annotations

import statistics

import torch
from sglang.kernels.ops.quantization.fp8_kernel import (
    sglang_per_token_group_quant_fp8,
)

from candidate import fused_v_apply_quant


def stock(a, b):
    rows = a.shape[1]
    hidden = torch.empty((rows, 16384), device=a.device, dtype=torch.bfloat16)
    torch.bmm(a, b, out=hidden.view(rows, 64, 256).transpose(0, 1))
    return sglang_per_token_group_quant_fp8(
        hidden,
        128,
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=True,
    )


def event_us(fn, repeat=9, inner=100):
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeat):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        for _ in range(inner):
            fn()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end) * 1000.0 / inner)
    return samples


def main():
    torch.manual_seed(20260802)
    rows = 16
    a_parent = torch.randn(
        (rows, 64, 512), device="cuda", dtype=torch.bfloat16
    )
    b_parent = torch.randn(
        (64, 256, 512), device="cuda", dtype=torch.bfloat16
    )
    a = a_parent.transpose(0, 1)
    b = b_parent.transpose(-2, -1)
    reference = stock(a, b)
    candidate = fused_v_apply_quant(a, b)
    torch.cuda.synchronize()
    print(
        "mismatches",
        "fp8=", int((candidate[0] != reference[0]).sum()),
        "scale=", int((candidate[1] != reference[1]).sum()),
        "a_stride=", a.stride(),
        "b_stride=", b.stride(),
    )
    ref_samples = event_us(lambda: stock(a, b))
    cand_samples = event_us(lambda: fused_v_apply_quant(a, b))
    print("stock_us", statistics.median(ref_samples), ref_samples)
    print("candidate_us", statistics.median(cand_samples), cand_samples)
    print("speedup", statistics.median(ref_samples) / statistics.median(cand_samples))


if __name__ == "__main__":
    main()
