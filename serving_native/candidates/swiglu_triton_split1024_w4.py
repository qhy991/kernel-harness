"""Task-25 two-program row-split Triton candidate."""

from serving_native.candidates.swiglu_triton_common import (
    ARTIFACT_PATHS,
    DECLARED_FALLBACK,
    run_variant,
)

CANDIDATE_IDENTITY = "Task25 Triton split1024_w4 direct-packed UE8M0"


def run(inputs, runtime):
    return run_variant(inputs, runtime, "split1024_w4")
