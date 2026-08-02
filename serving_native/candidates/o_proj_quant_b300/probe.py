"""One-GPU correctness and event-timing probe for the o_proj quant kernel."""

from __future__ import annotations

import argparse
import statistics

import torch
from sglang.kernels.ops.quantization.fp8_kernel import (
    sglang_per_token_group_quant_fp8,
)

from candidate import quantize


def stock(hidden: torch.Tensor):
    return sglang_per_token_group_quant_fp8(
        hidden,
        128,
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=True,
    )


def event_us(fn, *, warmup: int, repeats: int, inner: int) -> list[float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        for _ in range(inner):
            fn()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end) * 1000.0 / inner)
    return samples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--inner", type=int, default=200)
    args = parser.parse_args()

    torch.manual_seed(20260802)
    hidden = torch.randn(
        (args.rows, 16384), device="cuda", dtype=torch.bfloat16
    )
    reference_values, reference_scales = stock(hidden)
    torch.cuda.synchronize()
    print(
        "reference",
        "scale_shape=", tuple(reference_scales.shape),
        "scale_stride=", reference_scales.stride(),
        "scale_head=", reference_scales[0, :8].tolist(),
    )

    variants = (16, 32, 64, 128)
    for groups_per_block in variants:
        values, scales = quantize(hidden, groups_per_block)
        torch.cuda.synchronize()
        print(
            f"variant={groups_per_block}",
            "value_mismatches=", int((values != reference_values).sum()),
            "scale_mismatches=", int((scales != reference_scales).sum()),
            "scale_head=", scales[0, :8].tolist(),
        )

    stock_samples = event_us(
        lambda: stock(hidden),
        warmup=args.warmup,
        repeats=args.repeats,
        inner=args.inner,
    )
    print(
        "stock",
        "median_us=", statistics.median(stock_samples),
        "samples_us=", [round(value, 4) for value in stock_samples],
    )
    for groups_per_block in variants:
        samples = event_us(
            lambda: quantize(hidden, groups_per_block),
            warmup=args.warmup,
            repeats=args.repeats,
            inner=args.inner,
        )
        median = statistics.median(samples)
        print(
            f"variant={groups_per_block}",
            "median_us=", median,
            "speedup=", statistics.median(stock_samples) / median,
            "samples_us=", [round(value, 4) for value in samples],
        )


if __name__ == "__main__":
    main()
