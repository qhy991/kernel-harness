"""Stock-source PSUM versus XOR-transpose-source PSUM."""

from serving_native.candidates.w13_prefill_common import artifact_paths

W13_PREFILL_REFERENCE_VARIANT = "psum"
W13_PREFILL_REFERENCE_LAYOUT = "psum"
W13_PREFILL_VARIANT = "xor"
W13_PREFILL_LAYOUT = "psum"
CANDIDATE_IDENTITY = "post1 W13 PSUM XOR packed-scale transpose"
IDENTITY_CONTROL = False
DECLARED_FALLBACK = False
ARTIFACT_PATHS = artifact_paths()


def run(inputs, runtime):
    return runtime.candidate_w13_prefill(inputs)
