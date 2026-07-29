"""Same-base row-map stock versus stock-source stage-8 W2 PSUM."""

from serving_native.candidates.w2_prefill_common import artifact_paths

W2_PREFILL_REFERENCE_VARIANT = "stock"
W2_PREFILL_REFERENCE_LAYOUT = "rowmap"
W2_PREFILL_VARIANT = "psum"
W2_PREFILL_LAYOUT = "psum"
CANDIDATE_IDENTITY = "post1 same-source W2 endpoint PSUM stage8"
IDENTITY_CONTROL = False
DECLARED_FALLBACK = False
ARTIFACT_PATHS = artifact_paths()


def run(inputs, runtime):
    return runtime.candidate_w2_prefill(inputs)
