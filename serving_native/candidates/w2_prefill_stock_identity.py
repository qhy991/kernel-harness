"""Distinct-DSO stock-row-map identity control for Task 30."""

from serving_native.candidates.w2_prefill_common import artifact_paths

W2_PREFILL_REFERENCE_VARIANT = "stock"
W2_PREFILL_REFERENCE_LAYOUT = "rowmap"
W2_PREFILL_VARIANT = "psum"
W2_PREFILL_LAYOUT = "rowmap"
CANDIDATE_IDENTITY = "post1 distinct-DSO W2 stock-source row-map control"
IDENTITY_CONTROL = False
DECLARED_FALLBACK = False
ARTIFACT_PATHS = artifact_paths()


def run(inputs, runtime):
    return runtime.candidate_w2_prefill(inputs)
