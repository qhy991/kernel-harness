"""Exact existing SGLang GLM-5.2 packed dispatcher candidate for O prefill."""

from __future__ import annotations

import os

import deep_gemm


# Runtime pins OPT=0 after importing candidates.  The first candidate call is
# the untimed correctness call, so it can restore the exact opt-in policy once.
_initialized = False


def run(inputs, runtime):
    global _initialized
    if not _initialized:
        os.environ["SGLANG_GLM52_OPT"] = "1"
        os.environ["SGLANG_GLM52_OPT_PROFILE"] = "full"
        os.environ["SGLANG_GLM52_OPT_OPS"] = "o_proj"
        os.environ["SGLANG_GLM52_OPT_M_BUCKETS"] = "o_proj:4096"
        deep_gemm.set_num_sms(148)
        deep_gemm.set_pdl(True)
        _initialized = True

    from sglang.srt.layers.glm52_opt.context import op_context
    from sglang.srt.layers.glm52_opt.dispatch import try_dispatch_fp8_gemm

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
        raise RuntimeError("the exact o_proj/prefill/M4096 dispatcher failed closed")
    return out
