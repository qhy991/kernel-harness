"""Task 04 B1 swap-AB/transpose-equivalent CUTLASS tile."""

from serving_native.candidates.attn_q_b_prefill_cutlass_b1_common import (
    ARTIFACT_PATHS,
    BUILD_METADATA,
    run_variant,
)

CANDIDATE_IDENTITY = (
    "task04:B1 CUTLASS4.2.1 2SM transpose-equivalent packed-K128 "
    "per-CTA-128x128x128"
)
CANDIDATE_CONFIGURATION = {
    "attempt": "B1-transpose-128",
    "formulation": "C^T=W*X^T with column-major logical D",
    "tile_per_cta": [128, 128, 128],
    "tile_two_cta": [256, 128, 128],
    "cluster": [2, 1, 1],
    "scale_format": "packed_int32_ue8m0_k128",
    "scale_workspace": False,
    "physical_transpose": False,
    "output_copy": False,
    "build": BUILD_METADATA,
}


def run(inputs, runtime):
    return run_variant(inputs, runtime, "run_transpose_128")
