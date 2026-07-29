"""Goal 02 exact packed-UE8M0 DeepGEMM compiled-N/K candidate.

The reference-owned runtime constructs only stock state.  This candidate owns
a separate layer-private ``Fp8LinearMethod`` over the exact same immutable
weight and scale tensors.  It changes only the DeepGEMM template key from the
stock dynamic M/N/K key to ``compiled_dims="nk"`` and never delegates to the
reference.
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

from serving_native.package_provenance import distribution_tree_record

CANDIDATE_IDENTITY = (
    "task02:layer-private fused-QKV-A prefill DeepGEMM compiled_dims='nk' a1"
)
_KERNEL_HARNESS_ROOT = Path(__file__).resolve().parents[2]
_SGLANG_ROOT = Path(
    os.environ.get("SGLANG_ROOT", _KERNEL_HARNESS_ROOT.parent / "sglang")
).resolve()
ARTIFACT_PATHS = (
    str(
        _SGLANG_ROOT
        / "python/sglang/kernels/ops/quantization/fp8_kernel.py"
    ),
    str(
        _SGLANG_ROOT
        / "python/sglang/srt/layers/deep_gemm_wrapper/configurer.py"
    ),
    str(
        _SGLANG_ROOT
        / "python/sglang/srt/layers/deep_gemm_wrapper/entrypoint.py"
    ),
    str(_SGLANG_ROOT / "python/sglang/srt/layers/quantization/fp8.py"),
    str(
        _SGLANG_ROOT
        / "python/sglang/srt/layers/quantization/fp8_utils.py"
    ),
    str(_SGLANG_ROOT / "python/sglang/srt/models/deepseek_v2.py"),
    str(_SGLANG_ROOT / "python/sglang/srt/environ.py"),
    str(_SGLANG_ROOT / "python/pyproject.toml"),
    str(_KERNEL_HARNESS_ROOT / "serving_native/package_provenance.py"),
)
_EXPECTED_DEEP_GEMM_TREE = {
    "version": "0.1.4",
    "tree_sha256": (
        "8d29fc1c1a74e41d03464617a58ce50f63c6570430e1b8815abae84e7d815ed4"
    ),
    "file_count": 872,
    "total_bytes": 29479319,
}
_DEEP_GEMM_TREE = distribution_tree_record("sgl-deep-gemm")
if _DEEP_GEMM_TREE != _EXPECTED_DEEP_GEMM_TREE:
    raise RuntimeError(
        "Task02 DeepGEMM distribution-tree identity mismatch: "
        f"expected {_EXPECTED_DEEP_GEMM_TREE}, found {_DEEP_GEMM_TREE}"
    )
CANDIDATE_CONFIGURATION = {
    "attempt": "A1",
    "compiled_dims": "nk",
    "stock_compiled_dims": "",
    "m": 4096,
    "n": 2624,
    "k": 6144,
    "block_size": [128, 128],
    "scale_format": "packed_int32_ue8m0",
    "pdl_change": False,
    "deep_gemm_distribution": _DEEP_GEMM_TREE,
}

_CANDIDATE_LAYERS: dict[tuple[int, int], object] = {}


def _validate_leaf_abi(
    a,
    b,
    a_scale,
    b_scale,
    block_size,
    output_dtype,
) -> None:
    import torch

    if (
        tuple(a.shape) != (4096, 6144)
        or a.dtype != torch.float8_e4m3fn
        or not a.is_cuda
        or not a.is_contiguous()
        or tuple(a_scale.shape) != (4096, 12)
        or a_scale.dtype != torch.int32
        or not a_scale.is_cuda
        or tuple(a_scale.stride()) != (1, 4096)
        or tuple(b.shape) != (2624, 6144)
        or b.dtype != torch.float8_e4m3fn
        or not b.is_cuda
        or not b.is_contiguous()
        or tuple(b_scale.shape) != (2624, 12)
        or b_scale.dtype != torch.int32
        or not b_scale.is_cuda
        or tuple(b_scale.stride()) != (1, 2624)
        or a.device != b.device
        or a.device != a_scale.device
        or a.device != b_scale.device
        or tuple(block_size) != (128, 128)
        or output_dtype != torch.bfloat16
    ):
        raise RuntimeError("Task02 A1 rejects non-production packed leaf ABI")


def _compiled_nk_gemm(
    a,
    b,
    a_scale,
    b_scale,
    block_size,
    output_dtype,
):
    import deep_gemm

    _validate_leaf_abi(a, b, a_scale, b_scale, block_size, output_dtype)
    out = a.new_empty((4096, 2624), dtype=output_dtype)
    deep_gemm.fp8_gemm_nt(
        (a, a_scale),
        (b, b_scale),
        out,
        compiled_dims="nk",
    )
    return out


def _compiled_nk_linear(
    input,
    weight,
    block_size,
    weight_scale,
    input_scale=None,
    bias=None,
):
    import torch

    from sglang.kernels.ops.quantization.fp8_kernel import (
        sglang_per_token_group_quant_fp8,
    )

    if (
        input_scale is not None
        or bias is not None
        or tuple(input.shape) != (4096, 6144)
        or input.dtype != torch.bfloat16
        or not input.is_cuda
        or not input.is_contiguous()
    ):
        raise RuntimeError("Task02 A1 rejects non-production BF16 apply ABI")
    q_input, x_scale = sglang_per_token_group_quant_fp8(
        input,
        128,
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=True,
    )
    return _compiled_nk_gemm(
        q_input,
        weight,
        x_scale,
        weight_scale,
        block_size,
        torch.bfloat16,
    )


def _candidate_layer(inputs):
    from sglang.srt.layers.quantization.fp8 import (
        Fp8Config,
        Fp8LinearMethod,
    )

    key = (id(inputs["weight_fp8"]), id(inputs["weight_scale"]))
    layer = _CANDIDATE_LAYERS.get(key)
    if layer is not None:
        if (
            layer.weight is not inputs["weight_fp8"]
            or layer.weight_scale_inv is not inputs["weight_scale"]
        ):
            raise RuntimeError("Task02 A1 candidate tensor identity cache drift")
        return layer

    config = Fp8Config(
        is_checkpoint_fp8_serialized=True,
        activation_scheme="dynamic",
        weight_block_size=[128, 128],
    )
    method = Fp8LinearMethod(config)
    method.w8a8_block_fp8_linear = _compiled_nk_linear
    layer = SimpleNamespace(
        weight=inputs["weight_fp8"],
        weight_scale_inv=inputs["weight_scale"],
        prefix="model.layers.0.self_attn.fused_qkv_a_proj_with_mqa",
        input_size_per_partition=6144,
        output_size_per_partition=2624,
        quant_method=method,
    )
    _CANDIDATE_LAYERS[key] = layer
    return layer


def run(inputs, runtime):
    if (
        runtime.workload.phase != "prefill"
        or runtime.workload.params.get("forward_mode") != "extend"
        or runtime.workload.params.get("m") != 4096
        or runtime.workload.params.get("n") != 2624
        or runtime.workload.params.get("k") != 6144
        or runtime.workload.params.get("projection_topology")
        != "replicated_attn_tp1_no_input_scatter_no_collective"
    ):
        raise RuntimeError("Task02 A1 rejects non-target workload metadata")

    boundary = runtime.workload.params.get("boundary")
    if boundary == "packed_gemm_leaf":
        return _compiled_nk_gemm(
            inputs["x_fp8"],
            inputs["weight_fp8"],
            inputs["x_scale"],
            inputs["weight_scale"],
            inputs["block_size"],
            runtime.torch.bfloat16,
        )
    if boundary not in (
        "fp8_linear_apply",
        "projection_split_two_rmsnorm",
    ):
        raise RuntimeError(f"Task02 A1 rejects boundary {boundary!r}")
    return runtime.run_fused_qkv_a_boundary(inputs, _candidate_layer(inputs))
