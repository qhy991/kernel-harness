"""B300 three-input post-DeepEP add+RMSNorm+quant megakernel candidate.

The CUDA source lives in the SGLang integration tree and is hash-pinned here so
the Harness result cannot silently measure a different external implementation.
Set ``SGLANG_ROOT`` to that checkout.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import torch
from torch.utils.cpp_extension import load


_SOURCE_SHA256 = "a52981e5e7d8fae97111f4fffb7630f994dcbcaf626bc43919dfccb71165b367"
_root = os.environ.get("SGLANG_ROOT")
if not _root:
    raise RuntimeError("SGLANG_ROOT must name the source checkout for this candidate")
_source = (
    Path(_root)
    / "python/sglang/srt/layers/glm52_opt/csrc/infini_fused_norm_quant.cu"
)
if not _source.is_file():
    raise RuntimeError(f"missing pinned CUDA source: {_source}")
_actual_sha256 = hashlib.sha256(_source.read_bytes()).hexdigest()
if _actual_sha256 != _SOURCE_SHA256:
    raise RuntimeError(
        f"CUDA source hash {_actual_sha256} != pinned {_SOURCE_SHA256}"
    )

_build_root = Path(
    os.environ.get("TORCH_EXTENSIONS_DIR", f"/tmp/kernel-harness-{os.getuid()}")
) / "moe_shared_add_norm_quant_b300"
_build_root.mkdir(parents=True, exist_ok=True)
_ext = load(
    name="kh_moe_shared_add_norm_quant_b300_a52981e5",
    sources=[str(_source)],
    extra_cuda_cflags=[
        "-O3",
        "-lineinfo",
        "--expt-relaxed-constexpr",
        "-gencode=arch=compute_100,code=sm_100",
    ],
    build_directory=str(_build_root),
    verbose=False,
)
_rows_per_block = int(os.environ.get("KH_SHARED_NQ_ROWS", "1"))
if _rows_per_block not in (1, 2, 4):
    raise RuntimeError("KH_SHARED_NQ_ROWS must be 1, 2, or 4")


def _ceil_align(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _outputs(shared: torch.Tensor):
    m, k = shared.shape
    normed = torch.empty_like(shared)
    x_fp8 = torch.empty_like(shared, dtype=torch.float8_e4m3fn)
    aligned_m = _ceil_align(m, 4)
    aligned_k = _ceil_align(k // 128, 4)
    scale = torch.empty(
        (aligned_k // 4, aligned_m), dtype=torch.int32, device=shared.device
    ).transpose(-1, -2)[:m, :]
    return normed, x_fp8, scale


def run(inputs: dict):
    normed, x_fp8, scale = _outputs(inputs["shared"])
    _ext.infini_fused_shared_add_rmsnorm_quant_ue8m0(
        inputs["shared"],
        inputs["routed"],
        inputs["routed_scale"],
        inputs["residual"],
        inputs["norm_weight"],
        normed,
        x_fp8,
        scale,
        inputs["eps"],
        _rows_per_block,
    )
    return normed, inputs["residual"], x_fp8, scale
