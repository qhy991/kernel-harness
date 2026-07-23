"""Production-ABI O-projection experiment using DeepGEMM ``compiled_dims='nk'``.

The serving-native inputs already contain the packed int32 UE8M0 scales used by
stock SGLang on Blackwell.  This candidate does not repack, copy, or otherwise
adapt them.  It changes only DeepGEMM's compile-specialization policy and keeps
the stock callable as a fail-closed fallback for every unsupported bucket.
"""

from __future__ import annotations

import deep_gemm


_SUPPORTED_M = frozenset({16, 32})
_N = 6144
_K = 16384


def _is_supported(inputs, torch) -> bool:
    x = inputs["x_fp8"]
    weight = inputs["weight_fp8"]
    return (
        x.ndim == 2
        and weight.ndim == 2
        and tuple(weight.shape) == (_N, _K)
        and int(x.shape[0]) in _SUPPORTED_M
        and int(x.shape[1]) == _K
        and x.is_contiguous()
        and weight.is_contiguous()
        and inputs["x_scale"].dtype == torch.int32
        and inputs["weight_scale"].dtype == torch.int32
        and list(inputs["block_size"]) == [128, 128]
    )


def run(inputs, runtime):
    torch = runtime.torch
    if not _is_supported(inputs, torch):
        return runtime.reference(inputs)

    x = inputs["x_fp8"]
    weight = inputs["weight_fp8"]
    out = x.new_empty((x.shape[0], weight.shape[0]), dtype=torch.bfloat16)
    deep_gemm.fp8_gemm_nt(
        (x, inputs["x_scale"]),
        (weight, inputs["weight_scale"]),
        out,
        compiled_dims="nk",
    )
    return out
