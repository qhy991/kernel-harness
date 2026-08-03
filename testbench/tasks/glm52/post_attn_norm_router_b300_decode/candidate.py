"""GLM-5.2 B300 Post-Attention Add+RMSNorm -> Router+Top-K (megakernel region) (decode) — the one file to edit for this task.

This file is the DEFAULT candidate, not the only one: `./run.sh --candidate PATH`
tests any .py defining run(inputs), from anywhere on disk, without touching the task.
Editing this file is just the convenient path.

Run `./run.sh --describe` for the full contract. The short version:

`inputs` is the frozen dict from glm52_ops.build_inputs. The very same dict feeds
the reference, so do NOT re-quantize, re-seed, or rebuild any tensor inside
run() — that would measure a different problem than the one the gate checked.

Tensors at M=1:

    hidden           (1, 6144)                torch.bfloat16
    residual         (1, 6144)                torch.bfloat16
    norm_weight      (6144,)                  torch.bfloat16
    router_weight_bf16 (256, 6144)              torch.bfloat16
    correction_bias  (256,)                   torch.float32
    _hidden0         (1, 6144)                torch.bfloat16
    _residual0       (1, 6144)                torch.bfloat16

Return exactly `(normed_bf16, residual, topk_weights, topk_ids)`; every logical output is gated. Correctness against glm52_ops.reference on these inputs is
FlashMLA's three-layer check: matching inf/nan positions, then every element
abs_err < abs_tol OR rel_err < 0.0157, then DeepGEMM's calc_diff
<= 5e-06. `./run.sh --describe` prints all of it.

Baseline to beat: the call below, timed CUPTI cold-L2 on these same inputs.

    ./run.sh
"""
from __future__ import annotations

import torch

from sgl_kernel import fused_add_rmsnorm
from sglang.jit_kernel.dsv3_router_gemm import dsv3_router_gemm
from sglang.jit_kernel.dsv4 import linear_bf16_fp32
from sglang.jit_kernel.moe_fused_gate import moe_fused_gate


def run(inputs: dict):
    # Exact production starting point. A real candidate must beat this complete
    # overlapped region while preserving both observable BF16 tensors byte-for-byte.
    hidden, residual = inputs["hidden"], inputs["residual"]
    fused_add_rmsnorm(
        hidden, residual, inputs["norm_weight"], inputs["eps"])
    if hidden.shape[0] <= 4:
        logits = dsv3_router_gemm(
            hidden, inputs["router_weight_bf16"], out_dtype=torch.float32)
    else:
        logits = linear_bf16_fp32(hidden, inputs["router_weight_bf16"])
    topk_weights, topk_ids = moe_fused_gate(
        logits,
        inputs["correction_bias"],
        inputs["topk"],
        scoring_func="sigmoid",
        renormalize=inputs["renormalize"],
        routed_scaling_factor=inputs["routed_scaling_factor"],
        apply_routed_scaling_factor_on_output=False,
    )
    return hidden, residual, topk_weights, topk_ids
