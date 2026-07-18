"""index_k_prefill: per-call lossless scale pre-pack + disable_ue8m0_cast.

DeepGEMM's default f32-scale path re-runs a 5-kernel transform (f32->ue8m0 pack +
TMA-aligned layout) on every call, which NCU shows costs ~24-29us and drags the
timed span to ~55% HBM even though the GEMM itself is ~74% HBM. Here we pre-pack the
scales once per call using DeepGEMM's own packed-ue8m0 layout helper and pass
disable_ue8m0_cast=True so the GEMM consumes them directly.

The pack reproduces DeepGEMM's own f32->ue8m0 conversion exactly (calc_diff==0 vs the
reference), so it is lossless repacking of the scale sidebands, not re-quantization.
The weight scale (one 128x128 block over N=128) is broadcast to the per-row (gran_mn=1)
representation the packed 1D1D kernel expects. Stateless: everything is recomputed per
call; no caching, no input mutation.
"""
from __future__ import annotations

import deep_gemm

deep_gemm.set_pdl(True)


def run(inputs: dict):
    out = inputs["out"]
    x, xs = inputs["x_fp8"], inputs["x_scale"]
    w, ws = inputs["w_fp8"], inputs["w_scale"]
    deep_gemm.set_pdl(True)
    xsp = deep_gemm.get_mn_major_tma_aligned_packed_ue8m0_tensor(xs)
    wsp = deep_gemm.get_mn_major_tma_aligned_packed_ue8m0_tensor(
        ws.expand(w.shape[0], ws.shape[1]).contiguous()
    )
    deep_gemm.fp8_gemm_nt(
        (x, xsp), (w, wsp), out, compiled_dims="mnk", disable_ue8m0_cast=True
    )
    return out
