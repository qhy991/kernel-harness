"""GLM-5.2 B300 V-Apply BMM+Quant -> O Projection (exact fusion region) (decode) — the one file to edit for this task.

This file is the DEFAULT candidate, not the only one: `./run.sh --candidate PATH`
tests any .py defining run(inputs), from anywhere on disk, without touching the task.
Editing this file is just the convenient path.

Run `./run.sh --describe` for the full contract. The short version:

`inputs` is the frozen dict from glm52_ops.build_inputs. The very same dict feeds
the reference, so do NOT re-quantize, re-seed, or rebuild any tensor inside
run() — that would measure a different problem than the one the gate checked.

Tensors at M=1:

    A_bf16           (64, 1, 512)             torch.bfloat16
    B_bf16           (64, 512, 256)           torch.bfloat16
    w_fp8            (6144, 16384)            torch.float8_e4m3fn
    w_scale          (6144, 32)               torch.int32
    out              (1, 6144)                torch.bfloat16

Return exactly `(out, x_fp8, packed_ue8m0_scale)`; every logical output is gated. Correctness against glm52_ops.reference on these inputs is
FlashMLA's three-layer check: matching inf/nan positions, then every element
abs_err < abs_tol OR rel_err < 0.0157, then DeepGEMM's calc_diff
<= 5e-06. `./run.sh --describe` prints all of it.

The production output buffer(s) are pre-allocated and may be written in place,
but the harness poisons every observable row before calling run(). Returning a
shared buffer unwritten therefore FAILS.

Baseline to beat: the call below, timed CUPTI cold-L2 on these same inputs.

    ./run.sh
"""
from __future__ import annotations

import deep_gemm
import torch
from sglang.kernels.ops.quantization.fp8_kernel import (
    sglang_per_token_group_quant_fp8,
)


def run(inputs: dict):
    # Starting point: the exact production BMM/layout/quant/o_proj sequence.
    hidden = torch.empty(
        (inputs["rows"], inputs["K"]),
        device=inputs["device"],
        dtype=torch.bfloat16,
    )
    torch.bmm(
        inputs["A_bf16"],
        inputs["B_bf16"],
        out=hidden.view(
            inputs["rows"], inputs["heads"], inputs["v_dim"]
        ).transpose(0, 1),
    )
    x_fp8, x_scale = sglang_per_token_group_quant_fp8(
        hidden,
        inputs["group_size"],
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=True,
    )
    out = inputs["out"]
    deep_gemm.fp8_gemm_nt(
        (x_fp8, x_scale),
        (inputs["w_fp8"], inputs["w_scale"]),
        out,
        compiled_dims=inputs["compiled_dims"],
    )
    if inputs["expose_quant_abi"]:
        return out, x_fp8, x_scale
    return (out,)
