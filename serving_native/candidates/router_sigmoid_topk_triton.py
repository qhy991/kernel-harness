"""Task 32 callable candidate for the bounded Triton and CUDA router portfolio."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

CANDIDATE_IDENTITY = "glm52_router_sigmoid_topk_task32_v2"
DECLARED_FALLBACK = False
_SELECTED_TACTIC = os.environ.get("TASK32_ROUTER_TACTIC", "")
if _SELECTED_TACTIC not in {"T1", "T2", "T3", "C1", "C2"}:
    raise RuntimeError(
        "TASK32_ROUTER_TACTIC must be exactly T1, T2, T3, C1, or C2"
    )

_SGLANG_ROOT = Path(os.environ["SGLANG_ROOT"]).resolve(strict=True)
ARTIFACT_PATHS = (
    str(
        (
            _SGLANG_ROOT / "python/sglang/jit_kernel/glm52_router_sigmoid_topk.py"
        ).resolve(strict=True)
    ),
    str(
        (_SGLANG_ROOT / "python/sglang/jit_kernel/moe_fused_gate.py").resolve(
            strict=True
        )
    ),
    str(
        (
            _SGLANG_ROOT
            / "python/sglang/jit_kernel/glm52_router_sigmoid_topk_cuda.py"
        ).resolve(strict=True)
    ),
    str(
        (
            _SGLANG_ROOT
            / "python/sglang/jit_kernel/csrc/moe/glm52_router_sigmoid_topk.cuh"
        ).resolve(strict=True)
    ),
)
CANDIDATE_CONFIGURATION = {
    "tactic": _SELECTED_TACTIC,
    "backend": "cuda" if _SELECTED_TACTIC.startswith("C") else "triton",
    "stock_algorithm": "unified_triton_block_m1_warp1",
    "fallback": False,
}


def run(inputs: dict[str, Any], runtime: Any) -> Any:
    if runtime.workload.family != "router_sigmoid_topk":
        raise RuntimeError("Task 32 candidate was invoked for a non-router workload")
    if _SELECTED_TACTIC.startswith("C"):
        from sglang.jit_kernel.glm52_router_sigmoid_topk_cuda import (
            glm52_router_sigmoid_topk_cuda,
        )

        return glm52_router_sigmoid_topk_cuda(
            inputs["logits"],
            inputs["bias"],
            tactic=_SELECTED_TACTIC,
        )

    from sglang.jit_kernel.glm52_router_sigmoid_topk import (
        glm52_router_sigmoid_topk,
    )

    return glm52_router_sigmoid_topk(
        inputs["logits"],
        inputs["bias"],
        tactic=_SELECTED_TACTIC,
    )
