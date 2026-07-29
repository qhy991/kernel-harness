"""Task 02 B1 CUTLASS 4.2.1 two-SM, per-CTA 128x256x128 tile."""

from __future__ import annotations

from serving_native.candidates import fused_qkv_a_prefill_cutlass_b1_128 as b1_128

CANDIDATE_IDENTITY = (
    "task02:B1 CUTLASS4.2.1 2SM packed-K128 per-CTA-128x256x128"
)
CANDIDATE_CONFIGURATION = dict(
    b1_128.CANDIDATE_CONFIGURATION,
    tile_per_cta=[128, 256, 128],
    tile_two_cta=[256, 256, 128],
)
ARTIFACT_PATHS = b1_128.ARTIFACT_PATHS


def run(inputs, runtime):
    if runtime.workload.params.get("boundary") != "packed_gemm_leaf":
        raise RuntimeError("Task02 B1 is a leaf-only feasibility candidate")
    a = inputs["x_fp8"]
    b = inputs["weight_fp8"]
    a_scale = inputs["x_scale"]
    b_scale = inputs["weight_scale"]
    output_dtype = runtime.torch.bfloat16
    b1_128.a1._validate_leaf_abi(
        a,
        b,
        a_scale,
        b_scale,
        inputs["block_size"],
        output_dtype,
    )
    out = a.new_empty((4096, 2624), dtype=output_dtype)
    b1_128.MODULE.run_256(a, b, a_scale, b_scale, out)
    return out
