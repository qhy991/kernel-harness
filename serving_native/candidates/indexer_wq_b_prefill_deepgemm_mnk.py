"""Task 12 current-source fixed-M/N/K DeepGEMM specialization."""

from serving_native.candidates.indexer_wq_b_prefill_deepgemm_common import (
    ARTIFACT_PATHS,
    DEEP_GEMM_TREE,
    DeepGemmVariant,
)

CANDIDATE_IDENTITY = "task12:A1 DeepGEMM compiled_dims='mnk'"
CANDIDATE_CONFIGURATION = {
    "attempt": "A1-mnk",
    "compiled_dims": "mnk",
    "immutable_m": 4096,
    "deep_gemm_distribution": DEEP_GEMM_TREE,
}
_VARIANT = DeepGemmVariant("mnk")
_VARIANT.register_custom_op("task12_indexer_wq_b_prefill_mnk")


def run(inputs, runtime):
    return _VARIANT.run(inputs, runtime)
