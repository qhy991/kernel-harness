"""Task-25 CUDA fallback: stock body with a live-assignment grid."""

from pathlib import Path

from sglang.srt.layers.glm52_opt import swiglu_quant, swiglu_quant_cuda


ARTIFACT_PATHS = (
    str(Path(swiglu_quant.__file__).resolve()),
    *swiglu_quant_cuda.artifact_paths(),
)
DECLARED_FALLBACK = False
CANDIDATE_IDENTITY = "Task25 CUDA stock-body valid-CTA direct-packed UE8M0"


def run(inputs, runtime):
    return runtime.candidate_swiglu(inputs, variant="cuda_valid_cta")
