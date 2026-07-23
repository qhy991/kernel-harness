"""Exercise SGLang's existing o_proj GLM-5.2 dispatch on the production ABI."""

from __future__ import annotations

import os


def run(inputs, runtime):
    from sglang.srt.layers.glm52_opt.context import op_context, set_forward_mode
    from sglang.srt.layers.glm52_opt.dispatch import try_dispatch_fp8_gemm
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    m = int(inputs["x_fp8"].shape[0])
    os.environ["SGLANG_GLM52_OPT"] = "1"
    os.environ["SGLANG_GLM52_OPT_PROFILE"] = "serving_safe"
    os.environ["SGLANG_GLM52_OPT_OPS"] = "o_proj"
    os.environ["SGLANG_GLM52_OPT_M_BUCKETS"] = f"o_proj:{m}"
    set_forward_mode(ForwardMode.DECODE, m)
    with op_context("o_proj"):
        out = try_dispatch_fp8_gemm(
            inputs["x_fp8"],
            inputs["weight_fp8"],
            inputs["x_scale"],
            inputs["weight_scale"],
            inputs["block_size"],
            runtime.torch.bfloat16,
        )
    if out is None:
        raise RuntimeError("SGLang o_proj dispatch unexpectedly selected stock fallback")
    return out
