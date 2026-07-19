"""GLM-5.2 o_proj decode — best-knob variant of the proven seed candidate.

Identical mechanism to `candidate/candidate.py` (same fused CUDA scale pack, byte-identical packed
UE8M0 bytes, same stateless per-call packing), differing ONLY in the DeepGEMM public launch knobs
that the Round-2 focused CROSS-PRODUCT (compiled_dims × PDL × num_sms × tc_util) found best for this
shape family: programmatic dependent launch (PDL) on, plus a per-shape (compiled_dims, num_sms,
tc_util) triple — M=16: (mnk, 148, 50); M=32: (mk, 74, 80). These are documented DeepGEMM launch
knobs, not a GEMM rewrite; they do not change correctness or the packed bytes. This variant is the
best legal configuration measured over 200 cross-product rows; it still MISSES the 40% ceiling
(gated ~32.2 / ~33.2 us), which is why the campaign disposition is a no-go. Kept as the recorded
best-achievable config, not as a target-meeting candidate.
"""
from __future__ import annotations
import os, warnings, torch, deep_gemm

_HERE = os.path.dirname(os.path.abspath(__file__))

# PDL is a launch knob (no cached data, no operand transform); set once at import, outside timing.
try:
    deep_gemm.set_pdl(True)
except Exception as _e:  # pragma: no cover
    warnings.warn(f"deep_gemm.set_pdl unavailable ({_e}); proceeding without PDL", RuntimeWarning)

# Per-shape best (compiled_dims, num_sms, tc_util) from the Round-2 cross-product.
_BEST = {16: ("mnk", 148, 50), 32: ("mk", 74, 80)}

_pack_scales = None
try:
    from torch.utils.cpp_extension import load as _load_ext
    _ext = _load_ext(name="glm52_oproj_decode_scale_pack",
                     sources=[os.path.join(_HERE, "scale_pack.cu")], verbose=False)
    _pack_scales = _ext.pack_scales
except Exception as _build_err:  # pragma: no cover
    _pack_scales = None
    warnings.warn(
        f"scale-pack CUDA extension failed to build ({type(_build_err).__name__}: {_build_err}); "
        f"falling back to the slower pure-torch packing path.", RuntimeWarning, stacklevel=2)


def _pack_scales_torch(x_scale, w_scale):
    from deep_gemm import get_mn_major_tma_aligned_packed_ue8m0_tensor as _packt
    n = w_scale.shape[0] * 128
    row_of_block = torch.arange(n, device=w_scale.device) // 128
    return _packt(x_scale), _packt(w_scale.index_select(-2, row_of_block))


@torch.no_grad()
def run(inputs: dict):
    x_fp8 = inputs["x_fp8"]; w_fp8 = inputs["w_fp8"]
    x_scale = inputs["x_scale"]; w_scale = inputs["w_scale"]; out = inputs["out"]
    if _pack_scales is not None:
        x_scale_packed, w_scale_packed = _pack_scales(x_scale, w_scale)
    else:
        x_scale_packed, w_scale_packed = _pack_scales_torch(x_scale, w_scale)
    # Per-shape best (compiled_dims, num_sms, tc_util) from the Round-2 cross-product; the knob
    # setters are cheap launch-config calls (no cached data, no operand transform).
    cd, nsms, tc = _BEST.get(x_fp8.shape[0], ("mnk", 148, 100))
    try:
        deep_gemm.set_num_sms(nsms); deep_gemm.set_tc_util(tc)
    except Exception:  # pragma: no cover
        pass
    deep_gemm.fp8_gemm_nt((x_fp8, x_scale_packed), (w_fp8, w_scale_packed), out, compiled_dims=cd)
    return out

