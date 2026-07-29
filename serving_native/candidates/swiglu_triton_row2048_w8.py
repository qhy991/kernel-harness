"""Task-25 one-program-per-live-row Triton candidate."""

from serving_native.candidates.swiglu_triton_common import (
    ARTIFACT_PATHS,
    DECLARED_FALLBACK,
    run_variant,
)

CANDIDATE_IDENTITY = "Task25 Triton row2048_w8 direct-packed UE8M0"


def run(inputs, runtime):
    return run_variant(inputs, runtime, "row2048_w8")
