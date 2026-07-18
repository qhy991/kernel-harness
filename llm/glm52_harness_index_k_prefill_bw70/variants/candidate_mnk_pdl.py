"""mnk + programmatic dependent launch (pdl=True) probe."""
from __future__ import annotations
import deep_gemm
deep_gemm.set_pdl(True)
def run(inputs: dict):
    out = inputs["out"]
    deep_gemm.set_pdl(True)
    deep_gemm.fp8_gemm_nt(
        (inputs["x_fp8"], inputs["x_scale"]),
        (inputs["w_fp8"], inputs["w_scale"]),
        out, compiled_dims="mnk",
    )
    return out
