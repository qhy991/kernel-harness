"""GLM-5.2 B300 Shared+Routed Add+Next RMSNorm+Quant (megakernel region) (decode) — the one file to edit for this task.

This file is the DEFAULT candidate, not the only one: `./run.sh --candidate PATH`
tests any .py defining run(inputs), from anywhere on disk, without touching the task.
Editing this file is just the convenient path.

Run `./run.sh --describe` for the full contract. The short version:

`inputs` is the frozen dict from glm52_ops.build_inputs. The very same dict feeds
the reference, so do NOT re-quantize, re-seed, or rebuild any tensor inside
run() — that would measure a different problem than the one the gate checked.

Tensors at M=1:

    shared           (1, 6144)                torch.bfloat16
    routed           (1, 6144)                torch.bfloat16
    routed_scale     2.5
    residual         (1, 6144)                torch.bfloat16
    norm_weight      (6144,)                  torch.bfloat16
    _shared0         (1, 6144)                torch.bfloat16
    _routed0         (1, 6144)                torch.bfloat16
    _residual0       (1, 6144)                torch.bfloat16

Return exactly `(normed_bf16, residual, x_fp8, packed_ue8m0_scale)`; every logical output is gated. Correctness against glm52_ops.reference on these inputs is
FlashMLA's three-layer check: matching inf/nan positions, then every element
abs_err < abs_tol OR rel_err < 0.0157, then DeepGEMM's calc_diff
<= 5e-06. `./run.sh --describe` prints all of it.

Baseline to beat: the call below, timed CUPTI cold-L2 on these same inputs.

    ./run.sh
"""
from __future__ import annotations

from sgl_kernel import fused_add_rmsnorm
from sglang.kernels.ops.quantization.fp8_kernel import (
    sglang_per_token_group_quant_fp8,
)


def run(inputs: dict):
    # Preserve routed scaling and the stored BF16 shared/routed sum.
    shared = inputs["shared"]
    residual = inputs["residual"]
    shared.add_(inputs["routed"], alpha=inputs["routed_scale"])
    fused_add_rmsnorm(shared, residual, inputs["norm_weight"], inputs["eps"])
    x_fp8, x_scale = sglang_per_token_group_quant_fp8(
        shared,
        inputs["group_size"],
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=True,
    )
    return shared, residual, x_fp8, x_scale
