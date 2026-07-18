"""Direction C — custom SM100 weight-streaming FP8 block-scaled GEMM candidate for GLM-5.2
o_proj decode. Builds the CUDA kernel (scale_gemm.cu) once at import via cpp_extension.load
(outside the timed window) and dispatches it per call. Stateless; consumes the frozen inputs
as given and writes bf16 `out` in place.

This is a comparison attempt against the packed-DeepGEMM winner (a plain CUDA-core weight
stream, no tcgen05/TMEM); it is not the final selected candidate.
"""
from __future__ import annotations

import os

import torch
from torch.utils.cpp_extension import load

_HERE = os.path.dirname(os.path.abspath(__file__))
_ext = load(
    name="glm52_oproj_decode_wstream_gemm",
    sources=[os.path.join(_HERE, "scale_gemm.cu")],
    verbose=False,
)


@torch.no_grad()
def run(inputs: dict):
    out = inputs["out"]
    _ext.wstream_gemm(inputs["x_fp8"], inputs["w_fp8"],
                      inputs["x_scale"], inputs["w_scale"], out)
    return out
