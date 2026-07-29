"""Task 04 B1 direct CUTLASS tile: per-CTA 128x256x128."""

from serving_native.candidates.attn_q_b_prefill_cutlass_b1_common import (
    ARTIFACT_PATHS,
    BUILD_METADATA,
    run_variant,
)

CANDIDATE_IDENTITY = (
    "task04:B1 CUTLASS4.2.1 2SM direct packed-K128 "
    "per-CTA-128x256x128"
)
CANDIDATE_CONFIGURATION = {
    "attempt": "B1-direct-256",
    "formulation": "C=X*W^T",
    "tile_per_cta": [128, 256, 128],
    "tile_two_cta": [256, 256, 128],
    "cluster": [2, 1, 1],
    "scale_format": "packed_int32_ue8m0_k128",
    "scale_workspace": False,
    "physical_transpose": False,
    "output_copy": False,
    "build": BUILD_METADATA,
}


def run(inputs, runtime):
    return run_variant(inputs, runtime, "run_direct_256")
