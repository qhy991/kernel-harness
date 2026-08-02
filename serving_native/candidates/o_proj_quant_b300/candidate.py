"""Specialized GLM-5.2 B300 o_proj input quantization.

The production boundary is M<=16, K=16384, group=128 and packed MN-major
UE8M0 scales. ``quantize`` is exposed for the initial kernel-only sweep; the
Harness task uses ``run`` to time the complete quant -> stock o_proj region.
"""

from __future__ import annotations

import os
from pathlib import Path

import deep_gemm
import torch
from torch.utils.cpp_extension import load


_HERE = Path(__file__).resolve().parent
_BUILD = Path(
    os.environ.get(
        "O_PROJ_QUANT_BUILD_DIR",
        f"/tmp/kernel-harness-{os.getuid()}/o_proj_quant_b300",
    )
)
_BUILD.mkdir(parents=True, exist_ok=True)
_ext = load(
    name="kh_o_proj_quant_b300_v1",
    sources=[str(_HERE / "o_proj_quant.cu")],
    extra_cuda_cflags=[
        "-O3",
        "-lineinfo",
        "--expt-relaxed-constexpr",
        "-gencode=arch=compute_100,code=sm_100",
    ],
    build_directory=str(_BUILD),
    verbose=False,
)


def _ceil_align(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _alloc_outputs(rows: int, hidden: int, device):
    values = torch.empty(
        (rows, hidden), device=device, dtype=torch.float8_e4m3fn
    )
    groups = hidden // 128
    aligned_rows = _ceil_align(rows, 4)
    aligned_groups = _ceil_align(groups, 4)
    scales = torch.empty(
        (aligned_groups // 4, aligned_rows),
        device=device,
        dtype=torch.int32,
    ).transpose(-1, -2)[:rows, :]
    return values, scales


def quantize(hidden: torch.Tensor, groups_per_block: int = 32):
    values, scales = _alloc_outputs(
        hidden.shape[0], hidden.shape[1], hidden.device
    )
    _ext.o_proj_quant_ue8m0(hidden, values, scales, groups_per_block)
    return values, scales


def run(inputs: dict):
    values, scales = quantize(
        inputs["hidden"], int(inputs.get("groups_per_block", 32))
    )
    out = inputs["out"]
    deep_gemm.fp8_gemm_nt(
        (values, scales),
        (inputs["w_fp8"], inputs["w_scale"]),
        out,
        compiled_dims="nk",
    )
    return out, values, scales
