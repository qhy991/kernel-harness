"""Task 31 exact CuTe-DSL candidate adapter.

``TASK31_ROUTER_TACTIC`` is mandatory and must be one of A-D.  The adapter
never delegates to ``runtime.reference`` and intentionally has no fallback.
"""

from __future__ import annotations

import os
from pathlib import Path

CANDIDATE_API = "callable_v1"
CANDIDATE_IDENTITY = "glm52_router_logit_cutedsl_fp32_v1"
DECLARED_FALLBACK = False
_KERNEL_HARNESS_ROOT = Path(__file__).resolve().parents[2]
_SGLANG_ROOT = Path(
    os.environ.get("SGLANG_ROOT", _KERNEL_HARNESS_ROOT.parent / "sglang")
).resolve()
ARTIFACT_PATHS = (
    str(
        _SGLANG_ROOT
        / "python/sglang/jit_kernel/cutedsl_glm52_router_logit_gemm.py"
    ),
    str(_SGLANG_ROOT / "python/sglang/jit_kernel/cutedsl_bf16_gemm.py"),
    str(_SGLANG_ROOT / "python/sglang/jit_kernel/dsv4/gemm.py"),
    str(_SGLANG_ROOT / "python/sglang/srt/models/deepseek_v2.py"),
)
_SELECTED_TACTIC = os.environ.get("TASK31_ROUTER_TACTIC")
if _SELECTED_TACTIC not in ("A", "B", "C", "D"):
    raise RuntimeError("TASK31_ROUTER_TACTIC must explicitly select A, B, C, or D")
CANDIDATE_CONFIGURATION = {
    "tactic": _SELECTED_TACTIC,
    "stock_algorithm": "cublas",
}


def run(inputs, runtime):
    if runtime.workload.family != "router_logit_gemm":
        raise RuntimeError("Task 31 candidate used with a non-router workload")

    from sglang.jit_kernel.cutedsl_glm52_router_logit_gemm import (
        cutedsl_glm52_router_logit_gemm,
    )

    logits = cutedsl_glm52_router_logit_gemm(
        inputs["x"],
        inputs["weight"],
        tactic=_SELECTED_TACTIC,
    )
    return runtime.finish_router_result(inputs, logits)
