"""Fail-closed host and tensor contract for Task 07."""

from __future__ import annotations

from typing import Any

import torch


M_VALUES = (16, 32)
BOUNDARIES = {
    "prequant_down_leaf",
    "bf16_down_apply",
    "bf16_row_parallel_down_proj",
    "bf16_standalone_shared_block",
    "bf16_standalone_shared_overlap_merge",
}
WORKLOAD_BASES = (
    "shared_down_leaf_decode",
    "shared_down_apply_decode",
    "shared_down_proj_decode",
    "shared_expert_block_decode",
    "shared_expert_overlap_decode",
)
WORKLOAD_NAMES = {
    f"{base}_m{m}" for base in WORKLOAD_BASES for m in M_VALUES
}


def hot_boundary(runtime: Any) -> str:
    workload = runtime.workload
    boundary = workload.params.get("boundary")
    if (
        workload.name not in WORKLOAD_NAMES
        or workload.family != "shared_down"
        or workload.phase != "decode"
        or workload.world_size != 1
        or workload.params.get("m") not in M_VALUES
        or boundary not in BOUNDARIES
    ):
        raise RuntimeError("Task 07 candidate received non-promotional metadata")
    return boundary


def validate_contract(inputs: dict[str, Any], runtime: Any) -> str:
    boundary = hot_boundary(runtime)
    workload = runtime.workload
    p = workload.params
    common_metadata = {
        "n": 6144,
        "k": 2048,
        "hidden": 6144,
        "gate_up_n": 4096,
        "block_size": [128, 128],
        "layer_kind": "standalone_shared_expert",
        "layer_prefix": "sparse_layer.mlp.shared_experts",
        "weight_identity": "glm52_shared_expert_down_proj",
        "gate_up_weight_identity": "glm52_shared_expert_merged_gate_up",
        "weight_order": ["gate", "up"],
        "semantic_mode": "standalone_shared_down",
        "fused_shared_mode": False,
        "early_dense_mode": False,
        "routed_expert_mode": False,
        "shared_expert_tp1": True,
        "bias": False,
        "lora": False,
        "activation": "silu",
        "activation_clamp": None,
        "activation_alpha": None,
        "output_ownership": "caller_owned_bf16",
        "acceptance_topology": "external_tp8_dp8_ep8_checkpoint_lane",
    }
    if any(p.get(key) != value for key, value in common_metadata.items()):
        raise RuntimeError("Task 07 canonical workload metadata drifted")

    m = p["m"]
    x_bf16 = inputs["x_bf16"]
    x_fp8 = inputs["x_fp8"]
    x_scale = inputs["x_scale"]
    weight = inputs["weight_fp8"]
    weight_scale = inputs["weight_scale"]
    output = inputs["down_out"]
    hidden = inputs["hidden_bf16"]
    gate_up_weight = inputs["gate_up_weight_fp8"]
    gate_up_scale = inputs["gate_up_weight_scale"]
    routed = inputs["routed_output"]
    if (
        tuple(x_bf16.shape) != (m, 2048)
        or x_bf16.dtype != torch.bfloat16
        or not x_bf16.is_contiguous()
        or tuple(x_fp8.shape) != (m, 2048)
        or x_fp8.dtype != torch.float8_e4m3fn
        or not x_fp8.is_contiguous()
        or tuple(x_scale.shape) != (m, 4)
        or x_scale.dtype != torch.int32
        or x_scale.stride() != (1, m)
        or tuple(weight.shape) != (6144, 2048)
        or weight.dtype != torch.float8_e4m3fn
        or not weight.is_contiguous()
        or tuple(weight_scale.shape) != (6144, 4)
        or weight_scale.dtype != torch.int32
        or weight_scale.stride() != (1, 6144)
        or tuple(output.shape) != (m, 6144)
        or output.dtype != torch.bfloat16
        or not output.is_contiguous()
        or output.storage_offset() != 0
        or tuple(hidden.shape) != (m, 6144)
        or hidden.dtype != torch.bfloat16
        or not hidden.is_contiguous()
        or tuple(gate_up_weight.shape) != (4096, 6144)
        or gate_up_weight.dtype != torch.float8_e4m3fn
        or not gate_up_weight.is_contiguous()
        or tuple(gate_up_scale.shape) != (4096, 12)
        or gate_up_scale.dtype != torch.int32
        or gate_up_scale.stride() != (1, 4096)
        or tuple(routed.shape) != (m, 6144)
        or routed.dtype != torch.bfloat16
        or not routed.is_contiguous()
        or any(tensor.device.type != "cuda" for tensor in (
            x_bf16,
            x_fp8,
            x_scale,
            weight,
            weight_scale,
            output,
            hidden,
            gate_up_weight,
            gate_up_scale,
            routed,
        ))
    ):
        raise RuntimeError("Task 07 candidate received a non-promotional tensor ABI")
    return boundary
