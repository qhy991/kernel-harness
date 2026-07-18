"""mnk + set_num_sms(132) downward probe."""
from __future__ import annotations
import deep_gemm
def run(inputs: dict):
    out = inputs["out"]
    deep_gemm.set_num_sms(132)
    deep_gemm.fp8_gemm_nt(
        (inputs["x_fp8"], inputs["x_scale"]),
        (inputs["w_fp8"], inputs["w_scale"]),
        out, compiled_dims="mnk",
    )
    return out
