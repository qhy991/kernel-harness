"""Task 12 current-source dynamic-M/N/K identity control."""

from serving_native.candidates.indexer_wq_b_prefill_deepgemm_common import (
    ARTIFACT_PATHS,
    DEEP_GEMM_TREE,
    DeepGemmVariant,
)

CANDIDATE_IDENTITY = "task12:A0 DeepGEMM compiled_dims='' ownership-matched control"
CANDIDATE_CONFIGURATION = {
    "attempt": "A0-dynamic-control",
    "compiled_dims": "",
    "deep_gemm_distribution": DEEP_GEMM_TREE,
}
_VARIANT = DeepGemmVariant("")
_VARIANT.register_custom_op("task12_indexer_wq_b_prefill_dynamic")


def run(inputs, runtime):
    return _VARIANT.run(inputs, runtime)
