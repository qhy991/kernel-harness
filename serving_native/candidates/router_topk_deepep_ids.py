"""B300 candidate: directly store masked int64 router IDs for DeepEP."""

from __future__ import annotations

from sglang.jit_kernel.moe_fused_gate import moe_fused_gate


def run(inputs: dict):
    return moe_fused_gate(
        inputs["router_logits"],
        inputs["correction_bias"],
        inputs["topk"],
        scoring_func="sigmoid",
        renormalize=inputs["renormalize"],
        routed_scaling_factor=inputs["routed_scaling_factor"],
        apply_routed_scaling_factor_on_output=False,
        num_token_non_padded=inputs["num_token_non_padded"],
        output_ids_int64=True,
    )
