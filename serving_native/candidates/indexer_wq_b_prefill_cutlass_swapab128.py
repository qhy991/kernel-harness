"""Task 12 B1 transpose-equivalent/swap-AB 128x128x128 variant."""

from serving_native.candidates.indexer_wq_b_prefill_cutlass_b1_common import (
    ARTIFACT_PATHS,
    BUILD_METADATA,
    run_variant,
)

CANDIDATE_IDENTITY = "task12:B1 CUTLASS4.2.1 2SM swap-AB 128x128x128"
CANDIDATE_CONFIGURATION = {
    "attempt": "B1-swapab-128",
    "build": BUILD_METADATA,
}


def run(inputs, runtime):
    return run_variant(inputs, runtime, "run_transpose_128")
