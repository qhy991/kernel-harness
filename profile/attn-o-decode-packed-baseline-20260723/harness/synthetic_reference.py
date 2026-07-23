"""Identity candidate for the frozen float32-scale synthetic task."""

from __future__ import annotations

import deep_gemm


def run(inputs):
    deep_gemm.fp8_gemm_nt(
        (inputs["x_fp8"], inputs["x_scale"]),
        (inputs["w_fp8"], inputs["w_scale"]),
        inputs["out"],
    )
    return inputs["out"]
