"""Shared fail-closed wrapper for Task 12's three CUTLASS B1 variants."""

from __future__ import annotations

from typing import Any

from serving_native.candidates.task12_cutlass_b1 import (
    BUILD_METADATA,
    MODULE,
)
import torch
from sglang.srt.utils.custom_op import register_custom_op

ARTIFACT_PATHS = (
    __file__,
    BUILD_METADATA["builder"],
    BUILD_METADATA["generated_source"],
    BUILD_METADATA["module_path"],
    BUILD_METADATA["manifest"],
)


@register_custom_op(
    op_name="task12_indexer_wq_b_cutlass_direct128",
    mutates_args=["out"],
)
def _direct128(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    out: torch.Tensor,
) -> None:
    MODULE.run_direct_128(a, b, a_scale, b_scale, out)


@register_custom_op(
    op_name="task12_indexer_wq_b_cutlass_direct256",
    mutates_args=["out"],
)
def _direct256(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    out: torch.Tensor,
) -> None:
    MODULE.run_direct_256(a, b, a_scale, b_scale, out)


@register_custom_op(
    op_name="task12_indexer_wq_b_cutlass_swapab128",
    mutates_args=["out"],
)
def _swapab128(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    out: torch.Tensor,
) -> None:
    MODULE.run_transpose_128(a, b, a_scale, b_scale, out)


_CUSTOM_OPS = {
    "run_direct_128": _direct128,
    "run_direct_256": _direct256,
    "run_transpose_128": _swapab128,
}
def _gemm(
    a: Any,
    b: Any,
    a_scale: Any,
    b_scale: Any,
    block_size: Any,
    output_dtype: Any,
    launch_name: str,
) -> Any:
    from sglang.kernels.ops.quantization.fp8_kernel import (
        prepare_block_fp8_matmul_inputs,
    )

    m, n, k, out = prepare_block_fp8_matmul_inputs(
        a,
        b,
        a_scale,
        b_scale,
        block_size,
        output_dtype,
    )
    if (
        (m, n, k) != (4096, 4096, 2048)
        or tuple(a_scale.stride()) != (1, 4096)
        or tuple(b_scale.stride()) != (1, 4096)
    ):
        raise RuntimeError("Task 12 CUTLASS rejects non-production packed ABI")
    _CUSTOM_OPS[launch_name](a, b, a_scale, b_scale, out)
    return out


def _linear(
    input: Any,
    weight: Any,
    block_size: Any,
    weight_scale: Any,
    input_scale: Any = None,
    bias: Any = None,
    *,
    launch_name: str,
) -> Any:
    import torch
    from sglang.kernels.ops.quantization.fp8_kernel import (
        sglang_per_token_group_quant_fp8,
    )

    if (
        input_scale is not None
        or bias is not None
        or tuple(input.shape) != (4096, 2048)
        or input.dtype != torch.bfloat16
        or not input.is_cuda
        or not input.is_contiguous()
    ):
        raise RuntimeError("Task 12 CUTLASS rejects non-target apply ABI")
    q_input, x_scale = sglang_per_token_group_quant_fp8(
        input,
        128,
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=True,
    )
    return _gemm(
        q_input,
        weight,
        x_scale,
        weight_scale,
        block_size,
        torch.bfloat16,
        launch_name,
    )


def run_variant(
    inputs: dict[str, Any],
    runtime: Any,
    launch_name: str,
) -> Any:
    p = runtime.workload.params
    if (
        runtime.workload.phase != "prefill"
        or p.get("forward_mode") != "extend"
        or (p.get("m"), p.get("n"), p.get("k"))
        != (4096, 4096, 2048)
        or p.get("prefix")
        != "model.layers.3.self_attn.indexer.wq_b"
        or p.get("scale_format") != "packed_int32_ue8m0_k128"
    ):
        raise RuntimeError("Task 12 CUTLASS rejects workload metadata")
    if runtime.workload.family == "packed_fp8_gemm":
        if p.get("boundary") != "packed_gemm_leaf":
            raise RuntimeError("Task 12 CUTLASS leaf boundary mismatch")
        return _gemm(
            inputs["x_fp8"],
            inputs["weight_fp8"],
            inputs["x_scale"],
            inputs["weight_scale"],
            inputs["block_size"],
            runtime.torch.bfloat16,
            launch_name,
        )
    if runtime.workload.family != "indexer_wq_b_region":
        raise RuntimeError("Task 12 CUTLASS has no unsupported fallback")
    if inputs["boundary"] not in {
        "apply",
        "compute_q",
        "prepare_normal",
        "full_normal",
    }:
        raise RuntimeError("Task 12 CUTLASS region boundary mismatch")

    def linear(*args: Any, **kwargs: Any) -> Any:
        return _linear(*args, **kwargs, launch_name=launch_name)

    return inputs["region"].run_with_linear(inputs["boundary"], linear)
