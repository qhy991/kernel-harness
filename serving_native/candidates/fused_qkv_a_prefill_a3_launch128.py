"""Task 02 A3: exact-bucket private DeepGEMM 128-CTA source candidate."""

from __future__ import annotations

from types import SimpleNamespace

from serving_native.candidates import fused_qkv_a_prefill_direct_nk as a1
from serving_native.candidates.task02_private_deep_gemm import (
    A3_LAUNCH128,
    load_private_module,
)

CANDIDATE_IDENTITY = (
    "task02:A3 private DeepGEMM compiled_dims='nk', exact 128-CTA launch"
)
_MODULE, _PRIVATE_RECORD = load_private_module(A3_LAUNCH128)
CANDIDATE_CONFIGURATION = {
    "attempt": "A3",
    "compiled_dims": "nk",
    "source_change": "exact Task02 persistent launch num_sms 148 -> 128",
    "tile": [128, 224, 128],
    "cluster": [2, 1, 1],
    "stages": 6,
    "pdl_change": False,
    "packed_scale_abi": "stock_int32_ue8m0_k128",
    "private_deep_gemm": _PRIVATE_RECORD,
}
ARTIFACT_PATHS = (
    __file__,
    a1.__file__,
    __import__(
        "serving_native.candidates.task02_private_deep_gemm",
        fromlist=["__file__"],
    ).__file__,
)

_CANDIDATE_LAYERS: dict[tuple[int, int], object] = {}


def _private_gemm(a, b, a_scale, b_scale, block_size, output_dtype):
    a1._validate_leaf_abi(  # noqa: SLF001
        a, b, a_scale, b_scale, block_size, output_dtype
    )
    out = a.new_empty((4096, 2624), dtype=output_dtype)
    _MODULE.fp8_fp4_gemm_nt(
        a,
        a_scale,
        b,
        b_scale,
        out,
        None,
        None,
        None,
        None,
        "nk",
        False,
    )
    return out


def _private_linear(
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
        raise RuntimeError("Task02 A3 rejects non-production BF16 apply ABI")
    q_input, x_scale = sglang_per_token_group_quant_fp8(
        input,
        128,
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=True,
    )
    return _private_gemm(
        q_input,
        weight,
        x_scale,
        weight_scale,
        block_size,
        torch.bfloat16,
    )


def _candidate_layer(inputs):
    from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod

    key = (id(inputs["weight_fp8"]), id(inputs["weight_scale"]))
    layer = _CANDIDATE_LAYERS.get(key)
    if layer is not None:
        if (
            layer.weight is not inputs["weight_fp8"]
            or layer.weight_scale_inv is not inputs["weight_scale"]
        ):
            raise RuntimeError("Task02 A3 candidate tensor identity cache drift")
        return layer

    config = Fp8Config(
        is_checkpoint_fp8_serialized=True,
        activation_scheme="dynamic",
        weight_block_size=[128, 128],
    )
    method = Fp8LinearMethod(config)
    method.w8a8_block_fp8_linear = _private_linear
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
        raise RuntimeError("Task02 A3 rejects non-target workload metadata")

    boundary = runtime.workload.params.get("boundary")
    if boundary == "packed_gemm_leaf":
        return _private_gemm(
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
        raise RuntimeError(f"Task02 A3 rejects boundary {boundary!r}")
    return runtime.run_fused_qkv_a_boundary(inputs, _candidate_layer(inputs))

