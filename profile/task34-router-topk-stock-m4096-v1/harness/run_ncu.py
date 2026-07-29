#!/usr/bin/env python3
"""Launch one exact stock M4096 GLM-5.2 router TopK kernel for NCU."""

from __future__ import annotations

import os

import torch


def main() -> None:
    if os.environ.get("CUDA_VISIBLE_DEVICES") is None:
        raise RuntimeError("run through the campaign GPU scheduler")
    torch.cuda.set_device(0)
    device = torch.device("cuda", 0)
    generator = torch.Generator(device=device)
    generator.manual_seed(20260729)
    hidden = torch.randn(
        (4096, 6144), device=device, dtype=torch.bfloat16, generator=generator
    )
    logits = (
        torch.randn(
            (4096, 256), device=device, dtype=torch.float32, generator=generator
        )
        * 0.1
    )
    bias = (
        torch.randn((256,), device=device, dtype=torch.float32, generator=generator)
        * 0.02
    )

    from sglang.srt.layers.moe.topk import biased_grouped_topk_gpu

    def launch() -> tuple[torch.Tensor, torch.Tensor]:
        return biased_grouped_topk_gpu(
            hidden,
            logits,
            bias,
            topk=8,
            renormalize=True,
            num_expert_group=1,
            topk_group=1,
            num_fused_shared_experts=0,
            routed_scaling_factor=2.5,
            apply_routed_scaling_factor_on_output=False,
        )

    for _ in range(10):
        launch()
    torch.cuda.synchronize()
    torch.cuda.profiler.start()
    weights, indices = launch()
    torch.cuda.profiler.stop()
    torch.cuda.synchronize()
    if weights.dtype != torch.float32 or indices.dtype != torch.int32:
        raise RuntimeError("stock output ABI drifted")
    print("variant=stock block_m=1 warps=1 grid=4096 m=4096 n=256 k=8")


if __name__ == "__main__":
    main()
