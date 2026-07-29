"""Minimal exact-path NCU harness for Task 25 stock and best Triton kernels."""

from __future__ import annotations

import argparse
import os

import torch


def _inputs(m: int) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device="cuda")
    generator.manual_seed(20260729)
    gateup = torch.randn(
        (32, 1024, 4096),
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    cpu_generator = torch.Generator(device="cpu")
    cpu_generator.manual_seed(20260722)
    expert_ids = torch.randint(
        32,
        (m * 8,),
        dtype=torch.int64,
        generator=cpu_generator,
    )
    masked_m = torch.bincount(expert_ids, minlength=32).to(
        device="cuda",
        dtype=torch.int32,
    )
    return gateup, masked_m


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--impl", required=True, choices=("stock", "triton"))
    parser.add_argument("--m", type=int, default=16, choices=(16, 32))
    args = parser.parse_args()

    # The reference must remain on the exact stock semantic route.
    os.environ["SGLANG_GLM52_OPT"] = "0"
    os.environ["SGLANG_MASKED_GEMM_FAST_ACT"] = "0"
    os.environ["SGLANG_OPT_USE_JIT_EP_ACTIVATION"] = "1"
    os.environ["SGLANG_DEEPGEMM_PDL"] = "1"
    torch.cuda.set_device(0)
    gateup, masked_m = _inputs(args.m)

    if args.impl == "stock":
        from sglang.srt.layers.moe.moe_runner.deep_gemm import (
            _varlen_deep_gemm_silu_mul_quant,
        )

        def launch():
            return _varlen_deep_gemm_silu_mul_quant(
                gateup,
                masked_m,
                group_size=128,
                topk=8,
            )

    else:
        from sglang.srt.layers.glm52_opt.swiglu_quant import (
            silu_mul_quant_packed_explicit,
        )

        def launch():
            return silu_mul_quant_packed_explicit(
                gateup,
                masked_m,
                group_size=128,
                topk=8,
                num_real_tokens=args.m,
                variant="row2048_w8",
            )

    last = None
    for _ in range(3):
        last = launch()
    torch.cuda.synchronize()
    last = launch()
    torch.cuda.synchronize()
    assert last[0].shape == (32, 1024, 2048)
    assert last[1].shape == (32, 1024, 4)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
