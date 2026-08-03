"""M=1 router->top-k fusion using a last-expert completion counter.

The production FlashInfer add+RMSNorm stays intact.  For M=1, the 256 expert
CTAs compute the same dsv3 dot products, publish logits, and increment one
persistent counter.  The last CTA performs sigmoid+bias+top-8.  Other shapes
fall back to the exact production reference while this mechanism is gated.
"""
from __future__ import annotations

import os
from pathlib import Path

import torch
from sgl_kernel import fused_add_rmsnorm
from sglang.jit_kernel.dsv3_router_gemm import dsv3_router_gemm
from sglang.jit_kernel.dsv4 import linear_bf16_fp32
from sglang.jit_kernel.moe_fused_gate import moe_fused_gate
from torch.utils.cpp_extension import load


_HERE = Path(__file__).resolve().parent
_BUILD = Path(
    os.getenv(
        "TORCH_EXTENSIONS_DIR",
        str(Path.home() / ".cache" / "kernel_harness_router_topk_atomic_v2"),
    )
)
_BUILD.mkdir(parents=True, exist_ok=True)
_ext = load(
    name="kernel_harness_router_topk_atomic_v2",
    sources=[str(_HERE / "router_topk_atomic.cu")],
    extra_cflags=["-O3"],
    extra_cuda_cflags=[
        "-O3",
        "-lineinfo",
        "--expt-relaxed-constexpr",
        "-gencode=arch=compute_100,code=sm_100",
    ],
    build_directory=str(_BUILD),
    verbose=False,
)

_COUNTERS: dict[int, torch.Tensor] = {}


def _reference_tail(inputs: dict):
    hidden = inputs["hidden"]
    if hidden.shape[0] <= 4:
        logits = dsv3_router_gemm(
            hidden, inputs["router_weight_bf16"], out_dtype=torch.float32
        )
    else:
        logits = linear_bf16_fp32(hidden, inputs["router_weight_bf16"])
    return moe_fused_gate(
        logits,
        inputs["correction_bias"],
        inputs["topk"],
        scoring_func="sigmoid",
        renormalize=inputs["renormalize"],
        routed_scaling_factor=inputs["routed_scaling_factor"],
        apply_routed_scaling_factor_on_output=False,
    )


def run(inputs: dict):
    hidden, residual = inputs["hidden"], inputs["residual"]
    fused_add_rmsnorm(hidden, residual, inputs["norm_weight"], inputs["eps"])
    if hidden.shape[0] != 1:
        topk_weights, topk_ids = _reference_tail(inputs)
        return hidden, residual, topk_weights, topk_ids

    device_index = hidden.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    counter = _COUNTERS.get(device_index)
    if counter is None:
        # Created by the first eager correctness call, before graph capture.
        # Every launch adds exactly 256, so the low byte remains zero at each
        # subsequent launch and no per-replay memset node is required.
        counter = torch.zeros((), dtype=torch.int32, device=hidden.device)
        _COUNTERS[device_index] = counter

    logits = torch.empty((1, 256), dtype=torch.float32, device=hidden.device)
    topk_weights = torch.empty((1, 8), dtype=torch.float32, device=hidden.device)
    topk_ids = torch.empty((1, 8), dtype=torch.int32, device=hidden.device)
    _ext.run(
        hidden,
        inputs["router_weight_bf16"],
        inputs["correction_bias"],
        logits,
        topk_weights,
        topk_ids,
        counter,
    )
    return hidden, residual, topk_weights, topk_ids
