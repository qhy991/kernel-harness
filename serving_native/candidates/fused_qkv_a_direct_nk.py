"""Task01 exact packed-UE8M0 compiled-N/K candidate.

The reference-owned runtime constructs only stock state. This module owns a
separate layer-private ``Fp8LinearMethod`` over the exact same immutable weight
and scale tensors. It never calls ``runtime.reference``.
"""

from __future__ import annotations

from types import SimpleNamespace

CANDIDATE_IDENTITY = (
    "task01:layer-private fused-QKV-A DeepGEMM compiled_dims='nk'"
)
ARTIFACT_PATHS = ()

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
        raise RuntimeError(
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
