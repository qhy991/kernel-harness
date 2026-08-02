"""B300 q_a RMSNorm + packed-UE8M0 quant producer, followed by stock q_b GEMM."""

from __future__ import annotations

import os
from pathlib import Path

import deep_gemm
import torch
from torch.utils.cpp_extension import load


_HERE = Path(__file__).resolve().parent
_BUILD = Path(
    os.environ.get(
        "Q_A_NORM_QUANT_BUILD_DIR",
        f"/tmp/kernel-harness-{os.getuid()}/q_a_norm_quant_q_b_b300",
    )
)
_BUILD.mkdir(parents=True, exist_ok=True)
_ext = load(
    name="kh_q_a_norm_quant_q_b_b300_v1",
    sources=[str(_HERE / "q_a_norm_quant.cu")],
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


def _alloc_quant_outputs(rows: int, hidden: int, device):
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


def run(inputs: dict):
    q_lora = inputs["qkv_a_projection"][:, : inputs["K"]]
    rows, hidden = q_lora.shape
    normed = torch.empty(
        (rows, hidden), device=q_lora.device, dtype=torch.bfloat16
    )
    x_fp8, x_scale = _alloc_quant_outputs(rows, hidden, q_lora.device)
    _ext.fused_q_a_rmsnorm_quant_ue8m0(
        q_lora,
        inputs["norm_weight"],
        normed,
        x_fp8,
        x_scale,
        inputs["eps"],
    )
    out = inputs["out"]
    deep_gemm.fp8_gemm_nt(
        (x_fp8, x_scale), (inputs["w_fp8"], inputs["w_scale"]), out
    )
    return out, normed
