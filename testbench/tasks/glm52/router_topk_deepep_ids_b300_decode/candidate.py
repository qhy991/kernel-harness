"""GLM-5.2 B300 Router Top-K+Mask+DeepEP Int64 IDs (fusion region) (decode) — the one file to edit for this task.

This file is the DEFAULT candidate, not the only one: `./run.sh --candidate PATH`
tests any .py defining run(inputs), from anywhere on disk, without touching the task.
Editing this file is just the convenient path.

Run `./run.sh --describe` for the full contract. The short version:

`inputs` is the frozen dict from glm52_ops.build_inputs. The very same dict feeds
the reference, so do NOT re-quantize, re-seed, or rebuild any tensor inside
run() — that would measure a different problem than the one the gate checked.

Tensors at M=1:

    router_logits    (1, 256)                 torch.float32
    correction_bias  (256,)                   torch.float32
    num_token_non_padded ()                       torch.int32

Return exactly `(topk_weights, masked_topk_ids_int64)`; every logical output is gated. Correctness against glm52_ops.reference on these inputs is
FlashMLA's three-layer check: matching inf/nan positions, then every element
abs_err < abs_tol OR rel_err < 0.0157, then DeepGEMM's calc_diff
<= 5e-06. `./run.sh --describe` prints all of it.

Baseline to beat: the call below, timed CUPTI cold-L2 on these same inputs.

    ./run.sh
"""
from __future__ import annotations

import torch

from sglang.jit_kernel.dsv4 import mask_topk_ids
from sglang.jit_kernel.moe_fused_gate import moe_fused_gate


def run(inputs: dict):
    # Exact producer-to-DeepEP ABI: int32 router -> mask -> int64 copy.
    topk_weights, topk_ids = moe_fused_gate(
        inputs["router_logits"],
        inputs["correction_bias"],
        inputs["topk"],
        scoring_func="sigmoid",
        renormalize=inputs["renormalize"],
        routed_scaling_factor=inputs["routed_scaling_factor"],
        apply_routed_scaling_factor_on_output=False,
    )
    mask_topk_ids(topk_ids, inputs["num_token_non_padded"])
    return topk_weights, topk_ids.to(torch.int64)
