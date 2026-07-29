"""Task-25 four-program group-owned Triton candidate."""

from serving_native.candidates.swiglu_triton_common import (
    ARTIFACT_PATHS,
    DECLARED_FALLBACK,
    run_variant,
)

CANDIDATE_IDENTITY = "Task25 Triton group512_w1 direct-packed UE8M0"


def run(inputs, runtime):
    return run_variant(inputs, runtime, "group512_w1")
