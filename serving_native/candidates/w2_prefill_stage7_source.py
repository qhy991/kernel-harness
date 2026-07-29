"""Stock-source W2 PSUM stage 8 versus exact-source stage 7."""

from serving_native.candidates.w2_prefill_common import artifact_paths

W2_PREFILL_REFERENCE_VARIANT = "psum"
W2_PREFILL_REFERENCE_LAYOUT = "psum"
W2_PREFILL_VARIANT = "stage7"
W2_PREFILL_LAYOUT = "psum"
CANDIDATE_IDENTITY = "post1 W2 PSUM exact-shape stage7 source effect"
IDENTITY_CONTROL = False
DECLARED_FALLBACK = False
ARTIFACT_PATHS = artifact_paths()


def run(inputs, runtime):
    return runtime.candidate_w2_prefill(inputs)
