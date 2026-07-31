"""Candidate: fuse `fused_add_rmsnorm` + `per_token_group_quant_fp8(ue8m0)` into
one kernel, then hand the result to the frozen `deep_gemm.fp8_gemm_nt`.

Region goes from 7 graph nodes to 6 (the two activation-side kernels become
one).  The GEMM is untouched — plan.md §3 records that hand-rolled FP8 GEMMs
measure 0.20-0.25x here, so this fuses *around* deep_gemm, not into it.

The normed bf16 activation is deliberately NOT written back to `hidden`.  It is
dead after quantization (SGLang's decoder layer consumes only the projection
output and the updated residual), and glm52_ops.cost() already models the region
without that store.  `GLM52_WRITE_HIDDEN=1` restores the store for A/B.
"""
from __future__ import annotations

import os
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

import deep_gemm

_HERE = Path(__file__).resolve().parent
_BUILD = os.environ.get(
    "GLM52_FUSION_BUILD_DIR",
    "/mnt/OS-oKqEXySb/home/qinhaiyan/ane-data/tmp/claude-1010/"
    "-home-qinhaiyan-glm52-fusion-goal-runs-worktrees-norm-quant-qkv-decode/"
    "9efd5f18-25a8-4a05-b8c7-2c94c8a62b1f/scratchpad/build_fused_norm_quant")
Path(_BUILD).mkdir(parents=True, exist_ok=True)

# Compiled at import time, i.e. outside every timed window.
_EXT = load(
    name="glm52_fused_norm_quant",
    sources=[str(_HERE / "fused_norm_quant.cu")],
    extra_cuda_cflags=["-O3", "--use_fast_math", "-gencode", "arch=compute_100,code=sm_100"],
    build_directory=_BUILD,
    is_python_module=False,   # the op is registered through TORCH_LIBRARY
    verbose=False,
)

_WRITE_HIDDEN = os.environ.get("GLM52_WRITE_HIDDEN", "0") == "1"
_ENABLE_PDL = os.environ.get("GLM52_FUSED_PDL", "1") == "1"

_FP8 = torch.float8_e4m3fn


def _ceil_align(x: int, a: int) -> int:
    return (x + a - 1) // a * a


def fused_norm_quant(hidden, residual, weight, eps, group_size):
    """One kernel: residual += hidden ; hidden_n = RMSNorm(residual)*weight ;
    (q, s) = per_token_group_quant_fp8(hidden_n, group_size, ue8m0, col-major,
    tma-aligned).  Returns (q, s) in exactly the layout deep_gemm expects.

    The scale buffer is built the same way SGLang builds it
    (`create_per_token_group_quant_fp8_output_scale`): an int32 tensor of shape
    (aligned_k // 4, aligned_mn) viewed transposed, so stride(0) == 1.
    """
    M, K = hidden.shape
    x_q = torch.empty((M, K), device=hidden.device, dtype=_FP8)
    aligned_mn = _ceil_align(M, 4)
    aligned_k = _ceil_align(K // group_size, 4)
    x_s_buf = torch.empty((aligned_k // 4, aligned_mn), device=hidden.device,
                          dtype=torch.int32)
    x_s = x_s_buf.transpose(0, 1)[:M, :]
    torch.ops.glm52_fusion.fused_add_rmsnorm_quant_ue8m0(
        hidden, residual, weight, x_q, x_s_buf, float(eps), aligned_mn,
        _ENABLE_PDL, _WRITE_HIDDEN)
    return x_q, x_s


def fused_norm_quant_mode(hidden, residual, weight, eps, group_size, mode):
    """Ablation entry point — modes 1-3 are numerically WRONG by construction
    and exist only so the kernel's own floor can be measured with the launch
    geometry and access pattern held fixed.  `run()` never reaches this."""
    M, K = hidden.shape
    x_q = torch.empty((M, K), device=hidden.device, dtype=_FP8)
    aligned_mn = _ceil_align(M, 4)
    aligned_k = _ceil_align(K // group_size, 4)
    x_s_buf = torch.empty((aligned_k // 4, aligned_mn), device=hidden.device,
                          dtype=torch.int32)
    torch.ops.glm52_fusion.fused_add_rmsnorm_quant_ue8m0_mode(
        hidden, residual, weight, x_q, x_s_buf, float(eps), aligned_mn,
        _ENABLE_PDL, _WRITE_HIDDEN, int(mode))
    return x_q, x_s_buf.transpose(0, 1)[:M, :]


def run(inputs: dict):
    return run_with_w_scale(inputs, inputs["w_scale"])


def run_with_w_scale(inputs: dict, w_scale):
    """`run`, but with the weight scale supplied.

    The measurement harness passes the packed int32 UE8M0 weight scale here to
    build the production-faithful denominator; `run` itself always uses the
    frozen `inputs["w_scale"]`, so the graded path is untouched.
    """
    hidden, residual = inputs["hidden"], inputs["residual"]
    x_fp8, x_scale = fused_norm_quant(hidden, residual, inputs["norm_weight"],
                                      inputs["eps"], inputs["group_size"])
    out = inputs["out"]
    deep_gemm.fp8_gemm_nt((x_fp8, x_scale), (inputs["w_fp8"], w_scale), out)
    return out, residual
