"""Schema-v2 candidate for the real Fp8LinearMethod.apply O-projection path."""

from sglang.srt.layers.glm52_opt.context import attn_o_direct_nk_context
from sglang.srt.model_executor.forward_batch_info import ForwardMode

CANDIDATE_IDENTITY = "goal27 GLM-5.2 attention O exact-apply fixed-N/K dispatch"
DECLARED_FALLBACK = False


def run(inputs, runtime):
    layer = inputs["candidate_layer"]
    with attn_o_direct_nk_context(
        ForwardMode.DECODE,
        int(inputs["x"].shape[0]),
    ):
        return layer.quant_method.apply(layer, inputs["x"])
