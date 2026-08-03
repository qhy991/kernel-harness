"""Cooperative norm -> router -> top-k megakernel, first B300 mechanism probe.

The extension is built at import time, before the harness enters correctness or
timing.  ``run`` allocates only graph-pool output/scratch tensors and launches one
cooperative kernel.  The CUDA entry point refuses a launch unless all 256 CTAs can
be resident at once, which is required by its two grid-wide barriers.
"""
from __future__ import annotations

import os
from pathlib import Path

import torch
from torch.utils.cpp_extension import load


_HERE = Path(__file__).resolve().parent
_BUILD = Path(
    os.getenv(
        "TORCH_EXTENSIONS_DIR",
        str(Path.home() / ".cache" / "kernel_harness_post_attn_router_coop_v1"),
    )
)
_BUILD.mkdir(parents=True, exist_ok=True)

_ext = load(
    name="kernel_harness_post_attn_router_coop_v1",
    sources=[str(_HERE / "post_attn_router_coop.cu")],
    extra_cflags=["-O3"],
    extra_cuda_cflags=[
        "-O3",
        "-lineinfo",
        "--expt-relaxed-constexpr",
        # B300 (SM103) executes the SM100 cubin.  Keeping one target also avoids
        # accidentally changing floating-point code generation between builds.
        "-gencode=arch=compute_100,code=sm_100",
    ],
    build_directory=str(_BUILD),
    verbose=False,
)


def run(inputs: dict):
    hidden = inputs["hidden"]
    residual = inputs["residual"]
    rows = hidden.shape[0]
    if rows not in (1, 2, 4, 8, 12, 16):
        raise ValueError(f"unsupported M={rows}")
    if inputs["topk"] != 8 or not inputs["renormalize"]:
        raise ValueError("coop_v1 is specialized for topk=8, renormalize=True")

    # The logits are cross-CTA scratch, not an observable output.  Allocation is
    # absorbed into CUDA Graph capture and excluded from replay timing.
    logits = torch.empty((rows, 256), dtype=torch.float32, device=hidden.device)
    topk_weights = torch.empty((rows, 8), dtype=torch.float32, device=hidden.device)
    topk_ids = torch.empty((rows, 8), dtype=torch.int32, device=hidden.device)
    _ext.run(
        hidden,
        residual,
        inputs["norm_weight"],
        inputs["router_weight_bf16"],
        inputs["correction_bias"],
        logits,
        topk_weights,
        topk_ids,
        float(inputs["eps"]),
    )
    return hidden, residual, topk_weights, topk_ids
