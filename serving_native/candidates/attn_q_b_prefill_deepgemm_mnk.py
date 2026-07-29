"""Task 04 exact-M current-source DeepGEMM compiled-M/N/K candidate."""

from serving_native.candidates.attn_q_b_prefill_deepgemm_common import (
    ARTIFACT_PATHS,
    DeepGemmVariant,
)

CANDIDATE_IDENTITY = "task04:current-source DeepGEMM compiled_dims='mnk'"
CANDIDATE_CONFIGURATION = {"attempt": "A1-mnk", "compiled_dims": "mnk"}
_VARIANT = DeepGemmVariant("mnk")


def run(inputs, runtime):
    return _VARIANT.run(inputs, runtime)
