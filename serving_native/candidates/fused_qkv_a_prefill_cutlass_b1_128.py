"""Task 02 B1 CUTLASS 4.2.1 two-SM, per-CTA 128x128x128 tile."""

from __future__ import annotations

from serving_native.candidates import fused_qkv_a_prefill_direct_nk as a1
from serving_native.candidates.task02_cutlass_b1 import BUILD_METADATA, MODULE

CANDIDATE_IDENTITY = (
    "task02:B1 CUTLASS4.2.1 2SM packed-K128 per-CTA-128x128x128"
)
CANDIDATE_CONFIGURATION = {
    "attempt": "B1",
    "tile_per_cta": [128, 128, 128],
    "tile_two_cta": [256, 128, 128],
    "cluster": [2, 1, 1],
    "scale_format": "packed_int32_ue8m0_k128",
    "scale_workspace": False,
    "physical_transpose": False,
    "pdl_change": False,
    "build": BUILD_METADATA,
}
ARTIFACT_PATHS = (
    __file__,
    BUILD_METADATA["source"],
    BUILD_METADATA["module_path"],
)


def _cutlass_gemm(a, b, a_scale, b_scale, block_size, output_dtype):
    a1._validate_leaf_abi(a, b, a_scale, b_scale, block_size, output_dtype)
    out = a.new_empty((4096, 2624), dtype=output_dtype)
    MODULE.run_128(a, b, a_scale, b_scale, out)
    return out


def run(inputs, runtime):
    if runtime.workload.params.get("boundary") != "packed_gemm_leaf":
        raise RuntimeError("Task02 B1 is a leaf-only feasibility candidate")
    return _cutlass_gemm(
        inputs["x_fp8"],
        inputs["weight_fp8"],
        inputs["x_scale"],
        inputs["weight_scale"],
        inputs["block_size"],
        runtime.torch.bfloat16,
    )
