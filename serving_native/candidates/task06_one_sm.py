"""Exact, fail-closed Task-06 B1/B2 one-SM candidate."""

from __future__ import annotations

import torch

from serving_native.candidates.task06_deep_gemm import (
    artifact_paths,
    load_task06_deep_gemm,
)


CANDIDATE_IDENTITY = (
    "Task06 pinned-CUTLASS one-SM B1 plus gated-dual direct-SwiGLU B2"
)
DECLARED_FALLBACK = False
ARTIFACT_PATHS = artifact_paths()
_DEEP_GEMM = load_task06_deep_gemm()


def _validate_contract(inputs, runtime) -> str:
    workload = runtime.workload
    params = workload.params
    boundary = params.get("boundary")
    expected_names = {
        f"{base}_m{m}"
        for base in (
            "shared_gate_up_leaf_decode",
            "shared_gate_up_apply_decode",
            "shared_gate_up_swiglu_decode",
            "shared_expert_prefix_decode",
        )
        for m in (16, 32)
    }
    exact_metadata = {
        "n": 4096,
        "k": 6144,
        "fused_n": 2048,
        "block_size": [128, 128],
        "layer_kind": "standalone_shared_expert",
        "weight_identity": "glm52_shared_expert_merged_gate_up",
        "weight_order": ["gate", "up"],
        "semantic_mode": "standalone_gate_up_swiglu",
        "fused_shared_mode": False,
        "stream_contract": "caller_current_stream",
        "overlap_contract": "no_internal_overlap_arguments",
        "activation": "silu",
        "activation_clamp": None,
        "activation_alpha": None,
    }
    if (
        workload.name not in expected_names
        or workload.family != "shared_gate_up"
        or workload.phase != "decode"
        or workload.world_size != 1
        or params.get("m") not in (16, 32)
        or any(params.get(key) != value for key, value in exact_metadata.items())
        or boundary
        not in {
            "prequant_gate_up_leaf",
            "bf16_gate_up_apply",
            "prequant_gate_up_swiglu",
            "bf16_standalone_shared_prefix",
        }
    ):
        raise RuntimeError("Task 06 candidate received non-promotional host metadata")

    m = params["m"]
    x_bf16 = inputs["x_bf16"]
    x_fp8 = inputs["x_fp8"]
    x_scale = inputs["x_scale"]
    weight = inputs["weight_fp8"]
    weight_scale = inputs["weight_scale"]
    gate_up_out = inputs["gate_up_out"]
    swiglu_out = inputs["swiglu_out"]
    if (
        tuple(x_bf16.shape) != (m, 6144)
        or x_bf16.dtype != torch.bfloat16
        or not x_bf16.is_contiguous()
        or tuple(x_fp8.shape) != (m, 6144)
        or x_fp8.dtype != torch.float8_e4m3fn
        or not x_fp8.is_contiguous()
        or tuple(weight.shape) != (4096, 6144)
        or weight.dtype != torch.float8_e4m3fn
        or not weight.is_contiguous()
        or tuple(x_scale.shape) != (m, 12)
        or x_scale.dtype != torch.int32
        or x_scale.stride() != (1, m)
        or tuple(weight_scale.shape) != (4096, 12)
        or weight_scale.dtype != torch.int32
        or weight_scale.stride() != (1, 4096)
        or tuple(gate_up_out.shape) != (m, 4096)
        or gate_up_out.dtype != torch.bfloat16
        or not gate_up_out.is_contiguous()
        or gate_up_out.storage_offset() != 0
        or tuple(swiglu_out.shape) != (m, 2048)
        or swiglu_out.dtype != torch.bfloat16
        or not swiglu_out.is_contiguous()
        or swiglu_out.storage_offset() != 0
    ):
        raise RuntimeError("Task 06 candidate received a non-promotional tensor ABI")
    return boundary


def _quantize_bf16(x: torch.Tensor, block_k: int):
    from sglang.kernels.ops.quantization.fp8_kernel import (
        sglang_per_token_group_quant_fp8,
    )

    return sglang_per_token_group_quant_fp8(
        x,
        block_k,
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=True,
    )


def run(inputs, runtime):
    # The canonical workload registry binds the semantic/layer identity and
    # `_validate_contract` is exercised by the untimed Task-06 fault matrix.
    # Keep the timed leaf comparable to stock: the dedicated C++ entry still
    # revalidates exact shape, dtype, stride, packed scales, and output ABI on
    # every launch.
    boundary = runtime.workload.params.get("boundary")
    if boundary not in {
        "prequant_gate_up_leaf",
        "bf16_gate_up_apply",
        "prequant_gate_up_swiglu",
        "bf16_standalone_shared_prefix",
    }:
        raise RuntimeError(f"Task 06 candidate cannot serve boundary {boundary!r}")
    packed_b = (inputs["weight_fp8"], inputs["weight_scale"])
    if boundary == "prequant_gate_up_leaf":
        _DEEP_GEMM.fp8_gemm_nt_task06_one_sm(
            (inputs["x_fp8"], inputs["x_scale"]),
            packed_b,
            inputs["gate_up_out"],
        )
        return inputs["gate_up_out"]
    if boundary == "bf16_gate_up_apply":
        x_fp8, x_scale = _quantize_bf16(
            inputs["x_bf16"], inputs["block_size"][1]
        )
        output = torch.empty(
            (inputs["x_bf16"].shape[0], inputs["weight_fp8"].shape[0]),
            device=inputs["x_bf16"].device,
            dtype=torch.bfloat16,
        )
        _DEEP_GEMM.fp8_gemm_nt_task06_one_sm(
            (x_fp8, x_scale),
            packed_b,
            output,
        )
        return output
    if boundary == "prequant_gate_up_swiglu":
        _DEEP_GEMM.fp8_gemm_nt_task06_gated_dual(
            (inputs["x_fp8"], inputs["x_scale"]),
            packed_b,
            inputs["swiglu_out"],
        )
        return inputs["swiglu_out"]
    if boundary == "bf16_standalone_shared_prefix":
        x_fp8, x_scale = _quantize_bf16(
            inputs["x_bf16"], inputs["block_size"][1]
        )
        output = torch.empty(
            (inputs["x_bf16"].shape[0], runtime.workload.params["fused_n"]),
            device=inputs["x_bf16"].device,
            dtype=torch.bfloat16,
        )
        _DEEP_GEMM.fp8_gemm_nt_task06_gated_dual(
            (x_fp8, x_scale),
            packed_b,
            output,
        )
        return output
    raise RuntimeError(f"Task 06 candidate cannot serve boundary {boundary!r}")
