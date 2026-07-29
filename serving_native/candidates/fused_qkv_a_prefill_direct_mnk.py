"""Goal 02 exact packed-UE8M0 DeepGEMM compiled-M/N/K candidate.

This is the single A2 specialization permitted by the task plan.  It keeps
the A1 layer-private integration and exact production tensors, changing only
the DeepGEMM compile key from ``nk`` to ``mnk`` for M4096/N2624/K6144.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from serving_native.candidates import fused_qkv_a_prefill_direct_nk as a1

CANDIDATE_IDENTITY = (
    "task02:layer-private fused-QKV-A prefill DeepGEMM compiled_dims='mnk' a2"
)
ARTIFACT_PATHS = (*a1.ARTIFACT_PATHS, str(Path(a1.__file__).resolve()))
CANDIDATE_CONFIGURATION = {
    **a1.CANDIDATE_CONFIGURATION,
    "attempt": "A2",
    "compiled_dims": "mnk",
    "comparison_parent": "A1 compiled_dims='nk'",
}

_CANDIDATE_LAYERS: dict[tuple[int, int], object] = {}


def _compiled_mnk_gemm(
    a,
    b,
    a_scale,
    b_scale,
    block_size,
    output_dtype,
):
    import deep_gemm

    a1._validate_leaf_abi(
        a,
        b,
        a_scale,
        b_scale,
        block_size,
        output_dtype,
    )
    out = a.new_empty((4096, 2624), dtype=output_dtype)
    deep_gemm.fp8_gemm_nt(
        (a, a_scale),
        (b, b_scale),
        out,
        compiled_dims="mnk",
    )
    return out


def _compiled_mnk_linear(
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
        raise RuntimeError("Task02 A2 rejects non-production BF16 apply ABI")
    q_input, x_scale = sglang_per_token_group_quant_fp8(
        input,
        128,
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=True,
    )
    return _compiled_mnk_gemm(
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
            raise RuntimeError("Task02 A2 candidate tensor identity cache drift")
        return layer

    config = Fp8Config(
        is_checkpoint_fp8_serialized=True,
        activation_scheme="dynamic",
        weight_block_size=[128, 128],
    )
    method = Fp8LinearMethod(config)
    method.w8a8_block_fp8_linear = _compiled_mnk_linear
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
        raise RuntimeError("Task02 A2 rejects non-target workload metadata")

    boundary = runtime.workload.params.get("boundary")
    if boundary == "packed_gemm_leaf":
        return _compiled_mnk_gemm(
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
        raise RuntimeError(f"Task02 A2 rejects boundary {boundary!r}")
    return runtime.run_fused_qkv_a_boundary(inputs, _candidate_layer(inputs))
