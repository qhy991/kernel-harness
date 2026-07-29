"""Task 34 callable candidate for the bounded M4096 Triton router portfolio."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

CANDIDATE_IDENTITY = "glm52_router_sigmoid_topk_prefill_task34_v1"
DECLARED_FALLBACK = False
_SELECTED_TACTIC = os.environ.get("TASK34_ROUTER_TACTIC", "")
if _SELECTED_TACTIC not in {"T1", "T2", "T3"}:
    raise RuntimeError("TASK34_ROUTER_TACTIC must be exactly T1, T2, or T3")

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
)
CANDIDATE_CONFIGURATION = {
    "tactic": _SELECTED_TACTIC,
    "backend": "triton",
    "stock_algorithm": "unified_triton_block_m1_warp1",
    "stock_router_gemm": "cublas_identical_both_arms",
    "fallback": False,
}


def run(inputs: dict[str, Any], runtime: Any) -> Any:
    if runtime.workload.family != "router_sigmoid_topk":
        raise RuntimeError("Task 34 candidate was invoked for a non-router workload")

    from sglang.jit_kernel.glm52_router_sigmoid_topk import (
        glm52_router_sigmoid_topk,
    )

    logits = inputs["logits"]
    if runtime.workload.params["boundary"] == "region":
        from sglang.jit_kernel.dsv4.gemm import linear_bf16_fp32

        logits = linear_bf16_fp32(inputs["hidden"], inputs["weight"])
    weights, indices = glm52_router_sigmoid_topk(
        logits,
        inputs["bias"],
        tactic=_SELECTED_TACTIC,
    )
    if runtime.workload.params["boundary"] == "leaf":
        return weights, indices
    return {
        "router_logits": logits,
        "topk_weights": weights,
        "topk_ids": indices,
    }
