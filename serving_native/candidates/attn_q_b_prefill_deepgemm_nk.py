"""Task 04 current-source DeepGEMM compiled-N/K candidate."""

from serving_native.candidates.attn_q_b_prefill_deepgemm_common import (
    ARTIFACT_PATHS,
    DeepGemmVariant,
)

CANDIDATE_IDENTITY = "task04:current-source DeepGEMM compiled_dims='nk'"
CANDIDATE_CONFIGURATION = {"attempt": "A1-nk", "compiled_dims": "nk"}
_VARIANT = DeepGemmVariant("nk")


def run(inputs, runtime):
    return _VARIANT.run(inputs, runtime)
