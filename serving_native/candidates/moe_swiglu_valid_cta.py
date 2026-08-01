"""B300 valid-CTA candidate for the masked MoE SwiGLU quant workload."""


def run(inputs, runtime):
    from sglang.srt.layers.glm52_opt.swiglu_quant import (
        silu_mul_quant_packed_explicit,
    )

    return silu_mul_quant_packed_explicit(
        inputs["gateup_output"],
        inputs["masked_m"],
        group_size=inputs["group_size"],
        topk=inputs["topk"],
        num_real_tokens=runtime.workload.params["decode_m"],
        variant="cuda_valid_cta",
    )
