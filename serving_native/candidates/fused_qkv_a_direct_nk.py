"""Task01 exact packed-UE8M0 compiled-N/K candidate.

The reference-owned runtime constructs only stock state. This module owns a
separate layer-private ``Fp8LinearMethod`` over the exact same immutable weight
and scale tensors. It never calls ``runtime.reference``.
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

from serving_native.package_provenance import distribution_tree_record

CANDIDATE_IDENTITY = (
    "task01:layer-private fused-QKV-A DeepGEMM compiled_dims='nk' v2"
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
        / "python/sglang/srt/layers/deep_gemm_wrapper/compile_utils.py"
    ),
    str(
        _SGLANG_ROOT
        / "python/sglang/srt/layers/deep_gemm_wrapper/configurer.py"
    ),
    str(
        _SGLANG_ROOT
        / "python/sglang/srt/layers/deep_gemm_wrapper/entrypoint.py"
    ),
    str(_SGLANG_ROOT / "python/sglang/srt/layers/glm52_opt/context.py"),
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
        "Task01 DeepGEMM distribution-tree identity mismatch: "
        f"expected {_EXPECTED_DEEP_GEMM_TREE}, found {_DEEP_GEMM_TREE}"
    )
CANDIDATE_CONFIGURATION = {
    "compiled_dims": "nk",
    "stock_compiled_dims": "",
    "deep_gemm_distribution": _DEEP_GEMM_TREE,
    "checkout_dependency_pin": "sgl-deep-gemm==0.1.4.post1",
}

_CANDIDATE_LAYERS: dict[tuple[int, int], object] = {}


def _candidate_layer(inputs):
    from sglang.srt.layers.quantization.fp8 import (
        Fp8Config,
        Fp8LinearMethod,
        configure_glm52_fused_qkv_a_decode_direct_nk,
    )
    from sglang.srt.layers.quantization.fp8_utils import (
        Glm52FusedQkvADecodeDirectNkRunner,
    )

    key = (id(inputs["weight_fp8"]), id(inputs["weight_scale"]))
    layer = _CANDIDATE_LAYERS.get(key)
    if layer is not None:
        if (
            layer.weight is not inputs["weight_fp8"]
            or layer.weight_scale_inv is not inputs["weight_scale"]
        ):
            raise RuntimeError("Task01 candidate tensor identity cache drift")
        return layer

    config = Fp8Config(
        is_checkpoint_fp8_serialized=True,
        activation_scheme="dynamic",
        weight_block_size=[128, 128],
    )
    method = Fp8LinearMethod(config)
    layer = SimpleNamespace(
        weight=inputs["weight_fp8"],
        weight_scale_inv=inputs["weight_scale"],
        prefix="model.layers.0.self_attn.fused_qkv_a_proj_with_mqa",
        input_size_per_partition=6144,
        output_size_per_partition=2624,
        quant_method=method,
    )
    if not configure_glm52_fused_qkv_a_decode_direct_nk(layer):
        raise RuntimeError(
            "explicit Task01 candidate preparation rejected the exact layer"
        )
    if not isinstance(
        layer.quant_method.w8a8_block_fp8_linear,
        Glm52FusedQkvADecodeDirectNkRunner,
    ):
        raise TypeError(
            "explicit Task01 candidate did not bind the layer-private runner"
        )
    _CANDIDATE_LAYERS[key] = layer
    return layer


def run(inputs, runtime):
    boundary = runtime.workload.params.get("boundary")
    if boundary == "packed_gemm_leaf":
        from sglang.kernels.ops.quantization.fp8_kernel import (
            w8a8_block_fp8_matmul_deepgemm_fused_qkv_a_compiled_nk,
        )

        return w8a8_block_fp8_matmul_deepgemm_fused_qkv_a_compiled_nk(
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
        raise RuntimeError(f"Task01 candidate rejects boundary {boundary!r}")

    from sglang.srt.layers.glm52_opt.context import (
        fused_qkv_a_direct_nk_context,
    )
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    layer = _candidate_layer(inputs)
    with fused_qkv_a_direct_nk_context(
        ForwardMode.DECODE,
        int(inputs["x_bf16"].shape[0]),
    ):
        return runtime.run_fused_qkv_a_boundary(inputs, layer)
