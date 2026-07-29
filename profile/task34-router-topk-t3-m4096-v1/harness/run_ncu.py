#!/usr/bin/env python3
"""Launch one exact Task 34 T3 M4096 router TopK kernel for NCU."""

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

    from sglang.jit_kernel.glm52_router_sigmoid_topk import (
        glm52_router_sigmoid_topk,
    )

    def launch() -> tuple[torch.Tensor, torch.Tensor]:
        return glm52_router_sigmoid_topk(logits, bias, tactic="T3")

    for _ in range(10):
        launch()
    torch.cuda.synchronize()
    torch.cuda.profiler.start()
    weights, indices = launch()
    torch.cuda.profiler.stop()
    torch.cuda.synchronize()
    if weights.dtype != torch.float32 or indices.dtype != torch.int32:
        raise RuntimeError("candidate output ABI drifted")
    print("variant=T3 block_m=4 warps=4 grid=1024 m=4096 n=256 k=8")


if __name__ == "__main__":
    main()
