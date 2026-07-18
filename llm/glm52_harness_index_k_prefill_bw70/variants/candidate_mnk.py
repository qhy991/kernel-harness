"""index_k_prefill variant: bake M, N and K as compile-time constants (compiled_dims="mnk").

For this operator the physical row count is always 65536 (S is fixed; the nominal M
label does not change the tensor shapes), so baking M is legitimate specialization of
the real single GEMM, not a fake per-label dispatch. Stateless, no re-quantization.
"""
from __future__ import annotations

import deep_gemm


def run(inputs: dict):
    out = inputs["out"]
    deep_gemm.fp8_gemm_nt(
        (inputs["x_fp8"], inputs["x_scale"]),
        (inputs["w_fp8"], inputs["w_scale"]),
        out,
        compiled_dims="mnk",
    )
    return out
