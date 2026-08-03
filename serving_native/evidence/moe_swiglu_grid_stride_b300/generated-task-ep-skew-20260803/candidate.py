"""Generated-task bridge for the route-complete B300 SwiGLU candidate."""

from __future__ import annotations


def artifact_paths() -> tuple[str, ...]:
    from sglang.srt.layers.glm52_opt import swiglu_quant
    from sglang.srt.layers.glm52_opt.swiglu_quant_cuda import (
        artifact_paths as cuda_artifact_paths,
    )

    return (str(swiglu_quant.__file__), *cuda_artifact_paths())


def run(inputs: dict):
    from sglang.srt.layers.glm52_opt.swiglu_quant import (
        silu_mul_quant_packed_into,
    )

    silu_mul_quant_packed_into(
        inputs["gate_up"],
        inputs["down_input"],
        inputs["down_scale_storage"],
        inputs["masked_m"],
        num_real_tokens=inputs["num_real_tokens"],
        variant="cuda_grid_stride",
    )
    return inputs["down_input"], inputs["down_scale_storage"].transpose(-1, -2)
