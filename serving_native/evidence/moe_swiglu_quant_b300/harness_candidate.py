"""Kernel-Harness bridge for the B300 valid-CTA SwiGLU+quant candidate.

This file deliberately uses the generated task's preallocated production ABI.
It is evidence for an audited candidate, not the task's default implementation.
"""

from __future__ import annotations


def run(inputs: dict):
    from sglang.srt.layers.glm52_opt.swiglu_quant import (
        silu_mul_quant_packed_into,
    )

    silu_mul_quant_packed_into(
        inputs["gate_up"],
        inputs["down_input"],
        inputs["down_scale_storage"],
        inputs["masked_m"],
        num_real_tokens=inputs["num_real_tokens"],
        variant="cuda_valid_cta",
    )
    return inputs["down_input"], inputs["down_scale_storage"].transpose(-1, -2)
