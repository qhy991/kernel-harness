"""Same-base row-map stock versus exact-source stage-7 W2 PSUM."""

from serving_native.candidates.w2_prefill_common import artifact_paths

W2_PREFILL_REFERENCE_VARIANT = "stock"
W2_PREFILL_REFERENCE_LAYOUT = "rowmap"
W2_PREFILL_VARIANT = "stage7"
W2_PREFILL_LAYOUT = "psum"
CANDIDATE_IDENTITY = "post1 W2 endpoint PSUM exact-shape stage7"
IDENTITY_CONTROL = False
DECLARED_FALLBACK = False
ARTIFACT_PATHS = artifact_paths()


def run(inputs, runtime):
    return runtime.candidate_w2_prefill(inputs)
