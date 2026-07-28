"""CUDA-Graph-only candidate for the real Fp8LinearMethod.apply boundary."""

CANDIDATE_IDENTITY = "goal27 GLM-5.2 attention O graph-only lifecycle arming"
DECLARED_FALLBACK = False


def run(inputs, runtime):
    if runtime.execution_mode != "cuda_graph":
        raise RuntimeError("the production candidate is graph-only")

    from sglang.srt.layers.quantization.fp8 import (
        arm_glm52_attn_o_decode_direct_nk_for_cuda_graph,
    )
    from sglang.srt.layers.quantization.fp8_utils import (
        deepgemm_w8a8_block_fp8_linear_attn_o_decode_direct_nk,
        deepgemm_w8a8_block_fp8_linear_with_fallback,
    )

    layer = inputs["candidate_layer"]
    method = layer.quant_method
    if (
        not getattr(layer, "_glm52_attn_o_decode_direct_nk_graph", False)
        or method.w8a8_block_fp8_linear
        is not deepgemm_w8a8_block_fp8_linear_with_fallback
    ):
        raise RuntimeError("candidate layer is not at the exact stock resting state")

    with arm_glm52_attn_o_decode_direct_nk_for_cuda_graph(
        inputs["candidate_model"]
    ) as armed:
        if (
            armed != 1
            or method.w8a8_block_fp8_linear
            is not deepgemm_w8a8_block_fp8_linear_attn_o_decode_direct_nk
        ):
            raise RuntimeError("candidate layer was not armed exactly once")
        output = method.apply(layer, inputs["x"])

    if (
        method.w8a8_block_fp8_linear
        is not deepgemm_w8a8_block_fp8_linear_with_fallback
    ):
        raise RuntimeError("candidate runner was not restored to exact stock")
    return output
