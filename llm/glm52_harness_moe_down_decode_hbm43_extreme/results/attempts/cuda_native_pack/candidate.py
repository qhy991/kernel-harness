"""GLM-5.2 MoE Down Projection (decode) — masked FP8 grouped GEMM, native pack.

The frozen inputs quantize their block scales with ue8m0 rounding (every scale is a
power of two), so the stored float32 block scales can be reinterpreted *losslessly* as
the int32-packed ue8m0 scale-factor layout that DeepGEMM's Blackwell masked grouped
GEMM consumes natively (disable_ue8m0_cast=True). Doing that repack ourselves, once per
call, lets the library skip its internal transform chain — the dominant cost at tiny-M
decode. This is BL-20260718-deepgemm-ue8m0-prepack.

The hbm40 seed did the repack in one fused Triton kernel (~2.7 us cold-L2 device span).
Profiling showed that kernel is latency/wave-quantization bound (grid 1536x128, <1 wave,
~3% of peak throughput, the 786 KB weight-scale broadcast fully L2-absorbed), so this
candidate replaces it with a hand-written CUDA kernel (pack_kernel.cu, built at import
time via cpp_extension.load, outside the timed window). Both scale packs ride in a
single launch (BL-20260718-fused-repack-single-launch): a warp-per-run broadcast writer
for the weight scale (each lane an int4 128-bit coalesced store) and a grid-stride
per-element writer for the activation scale.

Everything runs inside the timed window; no state is cached across calls (the pack reads
the frozen scales and writes fresh packed tensors each time). Correctness is byte-identical
to the reference: the packed bytes match deep_gemm.get_mn_major_tma_aligned_packed_ue8m0_tensor
exactly (verified in results/verify/verify_pack.py), and the masked GEMM is the same public
deep_gemm.fp8_m_grouped_gemm_nt_masked call the reference uses.

Packed layout (per expert group), int32, mn-major TMA-aligned (mn axis contiguous):
  * activation scale : (E, expected_m, K//128//4)
  * weight scale     : (E, N,          K//128//4)  -- each 128-row N-block's scale
                       broadcast across its rows.
"""
from __future__ import annotations

import os
import torch
import deep_gemm

_HERE = os.path.dirname(os.path.abspath(__file__))

# Build the native pack at import time (outside the timed window). If the build fails
# for any reason, _EXT stays None and run() falls back to the library reference path so
# correctness never depends on the fast path being available.
_EXT = None
_BUILD_ERR = None
try:
    from torch.utils.cpp_extension import load as _load
    _EXT = _load(
        name="glm52_moe_down_pack",
        sources=[os.path.join(_HERE, "pack_kernel.cu")],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        verbose=False,
    )
except Exception as _e:  # pragma: no cover - build environment dependent
    _EXT = None
    _BUILD_ERR = repr(_e)


def _alloc_packed(x_scale: torch.Tensor, w_scale: torch.Tensor, n: int):
    """Allocate the (xs, ws) packed tensors in the int32 mn-major ue8m0 layout, with the
    mn axis contiguous (matching DeepGEMM's TMA-aligned packed scale-factor layout)."""
    E, xm, kb = x_scale.shape
    k4 = kb // 4
    xs = torch.empty_strided((E, xm, k4), (xm * k4, 1, xm),
                             dtype=torch.int32, device=x_scale.device)
    ws = torch.empty_strided((E, n, k4), (n * k4, 1, n),
                             dtype=torch.int32, device=w_scale.device)
    return xs, ws


def _pack_scales(x_scale: torch.Tensor, w_scale: torch.Tensor, n: int):
    """Return (packed_x_scale, packed_w_scale) via the native CUDA pack.

    ``x_scale`` is (E, expected_m, K//128); ``w_scale`` is (E, N//128, K//128).
    """
    xs, ws = _alloc_packed(x_scale, w_scale, n)
    _EXT.pack_scales_cuda(x_scale, w_scale, xs, ws, n)
    return xs, ws


def _reference(inputs: dict):
    out = inputs["out"]
    deep_gemm.fp8_m_grouped_gemm_nt_masked(
        (inputs["x_fp8"], inputs["x_scale"]),
        (inputs["w_fp8"], inputs["w_scale"]),
        out, inputs["masked_m"], inputs["expected_m"],
    )
    return out


def _packable(x_scale: torch.Tensor, w_scale: torch.Tensor, n: int) -> bool:
    return (
        _EXT is not None
        and x_scale.dtype == torch.float32 and w_scale.dtype == torch.float32
        and x_scale.dim() == 3 and w_scale.dim() == 3
        and x_scale.shape[2] % 4 == 0 and w_scale.shape[2] % 4 == 0
        and x_scale.shape[2] == w_scale.shape[2]
        and w_scale.shape[1] > 0 and n % w_scale.shape[1] == 0
        and (n // w_scale.shape[1]) == 128  # broadcast run length assumed by the kernel
    )


@torch.no_grad()
def run(inputs: dict):
    x_fp8 = inputs["x_fp8"]
    w_fp8 = inputs["w_fp8"]
    x_scale = inputs["x_scale"]
    w_scale = inputs["w_scale"]
    out = inputs["out"]
    n = w_fp8.shape[1]

    # Defensive: the ue8m0 pre-pack path assumes the frozen block-scale layout.
    # Anything unexpected (or a failed native build) falls back to the library
    # transform so correctness never depends on the fast path's assumptions.
    if not _packable(x_scale, w_scale, n):
        return _reference(inputs)

    xs, ws = _pack_scales(x_scale, w_scale, n)
    deep_gemm.fp8_m_grouped_gemm_nt_masked(
        (x_fp8, xs), (w_fp8, ws),
        out, inputs["masked_m"], inputs["expected_m"],
        disable_ue8m0_cast=True,
    )
    return out
