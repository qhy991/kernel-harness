"""index_k_prefill variant: bake N and K as compile-time constants (compiled_dims="nk").

N=128 and K=6144 are frozen for this operator; only the physical row count is variable
(and here it is always 65536). Baking N,K lets the DeepGEMM JIT constant-fold the
K-loop trip count and the N-tile grid. Stateless, no re-quantization, single physical
GEMM on every call.
"""
from __future__ import annotations

import deep_gemm


def run(inputs: dict):
    out = inputs["out"]
    deep_gemm.fp8_gemm_nt(
        (inputs["x_fp8"], inputs["x_scale"]),
        (inputs["w_fp8"], inputs["w_scale"]),
        out,
        compiled_dims="nk",
    )
    return out
