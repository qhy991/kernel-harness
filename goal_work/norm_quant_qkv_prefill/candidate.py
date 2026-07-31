"""GLM-5.2 norm+quant -> fused_qkv_a GEMM (prefill) — fused candidate.

Replaces the first two of the three stock kernels with one Triton kernel:

    fused_add_rmsnorm(hidden, residual, w, eps)            \\  one kernel, the
    sglang_per_token_group_quant_fp8(hidden, 128, ue8m0)   /  activation never
    deep_gemm.fp8_gemm_nt((x_fp8, x_scale), (w_fp8, w_scale), out)   <- unchanged

The lever is that ``fused_add_rmsnorm`` writes the normalised [M,K] bf16
activation to HBM purely so the quant kernel can read it straight back, and
nothing downstream needs it: the harness gates ``(out, residual)`` only, and in
production the normalised activation is dead after the projection. Fusing the
two removes 2 x M x K bf16 of round-trip traffic (0.637x the norm+quant bytes)
and one CUDA-graph node.

The GEMM is untouched — hand-rolled FP8 GEMMs measured 0.20-0.25x against
DeepGEMM on this box, so the fusion goes *around* ``deep_gemm.fp8_gemm_nt``,
which still consumes the identical fp8 activation and identical packed UE8M0
scale layout it consumes today.

Bit-fidelity: BYTE-IDENTICAL to the stock pair at every shape — residual, x_fp8
and the packed scales all match exactly, and end-to-end calc_diff is 0.0. That is
required, not just nice: the harness's elementwise layer tolerates zero flipped
fp8 bytes (one flip perturbs its whole 2624-wide output row and costs ~49
failures) while calc_diff stays at 1e-8 and cannot see it. See fused_nq_cute.cu
for the reduction spec being cloned, and note that flashinfer's norm.cuh is NOT
the kernel that runs.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import deep_gemm  # noqa: E402

from fused_nq import make_scale_buffers                            # noqa: E402
from fused_nq_cute import fused_add_rmsnorm_quant_cute             # noqa: E402


def run(inputs: dict):
    """MUST return ``(out, residual)`` — both are gated."""
    hidden, residual = inputs["hidden"], inputs["residual"]
    M, K = hidden.shape

    # Allocated per call, exactly as sglang_per_token_group_quant_fp8 does
    # inside the reference. Nothing is cached across calls.
    x_fp8 = torch.empty((M, K), device=hidden.device, dtype=torch.float8_e4m3fn)
    s_base, s_view = make_scale_buffers(M, K, hidden.device)

    fused_add_rmsnorm_quant_cute(hidden, residual, inputs["norm_weight"],
                                 inputs["eps"], x_fp8, s_base, s_view)

    out = inputs["out"]
    deep_gemm.fp8_gemm_nt((x_fp8, s_view),
                          (inputs["w_fp8"], inputs["w_scale"]), out)
    return out, residual
