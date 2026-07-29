"""Task 02 same-source private DeepGEMM control candidate."""

from __future__ import annotations

from serving_native.candidates import fused_qkv_a_prefill_direct_nk as a1
from serving_native.candidates.task02_private_deep_gemm import (
    CONTROL,
    load_private_module,
)

CANDIDATE_IDENTITY = (
    "task02:private same-source control compiled_dims='nk', stock launch policy"
)
_MODULE, _PRIVATE_RECORD = load_private_module(CONTROL)
CANDIDATE_CONFIGURATION = {
    "attempt": "A3-control",
    "compiled_dims": "nk",
    "source_change": None,
    "private_deep_gemm": _PRIVATE_RECORD,
}
ARTIFACT_PATHS = (
    __file__,
    a1.__file__,
    __import__(
        "serving_native.candidates.task02_private_deep_gemm",
        fromlist=["__file__"],
    ).__file__,
)


def private_gemm(a, b, a_scale, b_scale, block_size, output_dtype):
    a1._validate_leaf_abi(  # noqa: SLF001
        a, b, a_scale, b_scale, block_size, output_dtype
    )
    out = a.new_empty((4096, 2624), dtype=output_dtype)
    _MODULE.fp8_fp4_gemm_nt(
        a,
        a_scale,
        b,
        b_scale,
        out,
        None,
        None,
        None,
        None,
        "nk",
        False,
    )
    return out


def run(inputs, runtime):
    if runtime.workload.params.get("boundary") != "packed_gemm_leaf":
        raise RuntimeError("Task02 private source control is a leaf-only control")
    return private_gemm(
        inputs["x_fp8"],
        inputs["weight_fp8"],
        inputs["x_scale"],
        inputs["weight_scale"],
        inputs["block_size"],
        runtime.torch.bfloat16,
    )

