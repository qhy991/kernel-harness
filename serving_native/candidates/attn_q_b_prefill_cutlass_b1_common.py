"""Shared fail-closed wrapper for Task 04's three CUTLASS B1 variants."""

from __future__ import annotations

from serving_native.candidates.attn_q_b_prefill_deepgemm_common import (
    validate_leaf_abi,
)
from serving_native.candidates.task04_cutlass_b1 import BUILD_METADATA, MODULE

ARTIFACT_PATHS = (
    __file__,
    BUILD_METADATA["source"],
    BUILD_METADATA["module_path"],
)
_OUTPUTS: dict[tuple[int, int, int, int, int], object] = {}


def _output_for(a, b, a_scale, b_scale, output_dtype):
    key = (
        int(a.data_ptr()),
        int(b.data_ptr()),
        int(a_scale.data_ptr()),
        int(b_scale.data_ptr()),
        int(a.device.index or 0),
    )
    out = _OUTPUTS.get(key)
    if out is None:
        out = a.new_empty((4096, 16384), dtype=output_dtype)
        _OUTPUTS[key] = out
    return out


def run_variant(inputs, runtime, launch_name: str):
    p = runtime.workload.params
    if (
        runtime.workload.name != "linear_attn_q_b_prefill_m4096"
        or runtime.workload.family != "packed_fp8_gemm"
        or runtime.workload.phase != "prefill"
        or p.get("boundary") != "packed_gemm_leaf"
        or p.get("forward_mode") != "extend"
        or (p.get("m"), p.get("n"), p.get("k"))
        != (4096, 16384, 2048)
        or p.get("stream_policy") != "attention_current_stream"
    ):
        raise RuntimeError("Task 04 B1 is exact-bucket leaf-only")
    a = inputs["x_fp8"]
    b = inputs["weight_fp8"]
    a_scale = inputs["x_scale"]
    b_scale = inputs["weight_scale"]
    validate_leaf_abi(
        a,
        b,
        a_scale,
        b_scale,
        inputs["block_size"],
        runtime.torch.bfloat16,
    )
    out = _output_for(
        a,
        b,
        a_scale,
        b_scale,
        runtime.torch.bfloat16,
    )
    getattr(MODULE, launch_name)(a, b, a_scale, b_scale, out)
    return out
