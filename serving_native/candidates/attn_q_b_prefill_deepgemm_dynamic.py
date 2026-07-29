"""Task 04 explicit current-source DeepGEMM compiled_dims='' control."""

from serving_native.candidates.attn_q_b_prefill_deepgemm_common import (
    ARTIFACT_PATHS,
    DeepGemmVariant,
)

CANDIDATE_IDENTITY = "task04:current-source DeepGEMM compiled_dims=''"
CANDIDATE_CONFIGURATION = {"attempt": "A1-dynamic", "compiled_dims": ""}
_VARIANT = DeepGemmVariant("")


def run(inputs, runtime):
    return _VARIANT.run(inputs, runtime)
