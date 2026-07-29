"""Pinned-stock row map versus byte-identical-source PSUM control."""

from serving_native.candidates.w13_prefill_common import artifact_paths

W13_PREFILL_REFERENCE_VARIANT = "stock"
W13_PREFILL_REFERENCE_LAYOUT = "rowmap"
W13_PREFILL_VARIANT = "psum"
W13_PREFILL_LAYOUT = "psum"
CANDIDATE_IDENTITY = "post1 same-source W13 endpoint PSUM"
IDENTITY_CONTROL = False
DECLARED_FALLBACK = False
ARTIFACT_PATHS = artifact_paths()


def run(inputs, runtime):
    return runtime.candidate_w13_prefill(inputs)
