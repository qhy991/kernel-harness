"""Distinct-DSO stock-row-map identity control."""

from serving_native.candidates.w13_prefill_common import artifact_paths

W13_PREFILL_REFERENCE_VARIANT = "stock"
W13_PREFILL_REFERENCE_LAYOUT = "rowmap"
W13_PREFILL_VARIANT = "psum"
W13_PREFILL_LAYOUT = "rowmap"
CANDIDATE_IDENTITY = "post1 distinct-DSO stock-source row-map control"
# This is deliberately not the runner's delegation-style identity control.
# The candidate arm launches a separately loaded post1 DSO so an explicitly
# selected candidate is never silently timed through runtime.reference().
IDENTITY_CONTROL = False
DECLARED_FALLBACK = False
ARTIFACT_PATHS = artifact_paths()


def run(inputs, runtime):
    return runtime.candidate_w13_prefill(inputs)
