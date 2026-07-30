"""Task 12 current-source fixed-N/K DeepGEMM specialization."""

from serving_native.candidates.indexer_wq_b_prefill_deepgemm_common import (
    ARTIFACT_PATHS,
    DEEP_GEMM_TREE,
    DeepGemmVariant,
)

CANDIDATE_IDENTITY = "task12:A1 DeepGEMM compiled_dims='nk'"
CANDIDATE_CONFIGURATION = {
    "attempt": "A1-nk",
    "compiled_dims": "nk",
    "deep_gemm_distribution": DEEP_GEMM_TREE,
}
_VARIANT = DeepGemmVariant("nk")
_VARIANT.register_custom_op("task12_indexer_wq_b_prefill_nk")


def run(inputs, runtime):
    return _VARIANT.run(inputs, runtime)
