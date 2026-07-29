"""Task 31 exact CuTe-DSL candidate adapter.

``TASK31_ROUTER_TACTIC`` is mandatory and must be one of A-D.  The adapter
enters through SGLang's production ``router_linear_bf16_fp32`` dispatcher,
never delegates to ``runtime.reference``, and intentionally has no fallback.
"""

from __future__ import annotations

import os
from pathlib import Path

from serving_native.package_provenance import distribution_tree_record

CANDIDATE_API = "callable_v1"
CANDIDATE_IDENTITY = "glm52_router_logit_cutedsl_fp32_v1"
DECLARED_FALLBACK = False
_KERNEL_HARNESS_ROOT = Path(__file__).resolve().parents[2]
_SGLANG_ROOT = Path(
    os.environ.get("SGLANG_ROOT", _KERNEL_HARNESS_ROOT.parent / "sglang")
).resolve()
ARTIFACT_PATHS = (
    str(_SGLANG_ROOT / "python/sglang/jit_kernel/cutedsl_glm52_router_logit_gemm.py"),
    str(_SGLANG_ROOT / "python/sglang/jit_kernel/cutedsl_bf16_gemm.py"),
    str(_SGLANG_ROOT / "python/sglang/jit_kernel/dsv4/gemm.py"),
    str(_SGLANG_ROOT / "python/sglang/srt/models/deepseek_v2.py"),
    str(_SGLANG_ROOT / "python/pyproject.toml"),
    str(_KERNEL_HARNESS_ROOT / "serving_native/package_provenance.py"),
)
_SELECTED_TACTIC = os.environ.get("TASK31_ROUTER_TACTIC")
if _SELECTED_TACTIC not in ("A", "B", "C", "D"):
    raise RuntimeError("TASK31_ROUTER_TACTIC must explicitly select A, B, C, or D")
_PROFILE_ID = "task31-b200-cublas-noaux-v1"
_EXPECTED_DISTRIBUTION_TREES = {
    "nvidia-cutlass-dsl": {
        "version": "4.5.2",
        "tree_sha256": "2ad5f54ffc68dc07ffab61cfc32cb0bbc3c95e443f2feaf9b01b39dd94eaa5ec",
        "file_count": 7,
        "total_bytes": 25187,
    },
    "nvidia-cutlass-dsl-libs-cu13": {
        "version": "4.5.2",
        "tree_sha256": "e8d4f870da9be2845d3153b7b3e4b765e6b333fbe7932d03cf27ae1d3162b825",
        "file_count": 201,
        "total_bytes": 196873122,
    },
    "cuda-bindings": {
        "version": "13.3.1",
        "tree_sha256": "f24d3784c9b02326a4841fa14d10319633352ad996e888099e562f8a0491adca",
        "file_count": 96,
        "total_bytes": 24725166,
    },
}
_DISTRIBUTION_TREES = {
    name: distribution_tree_record(name) for name in _EXPECTED_DISTRIBUTION_TREES
}
if _DISTRIBUTION_TREES != _EXPECTED_DISTRIBUTION_TREES:
    raise RuntimeError(
        "Task 31 JIT distribution-tree identity mismatch: "
        f"expected {_EXPECTED_DISTRIBUTION_TREES}, found {_DISTRIBUTION_TREES}"
    )
CANDIDATE_CONFIGURATION = {
    "tactic": _SELECTED_TACTIC,
    "stock_algorithm": "cublas",
    "distribution_trees": _DISTRIBUTION_TREES,
}


def run(inputs, runtime):
    if runtime.workload.family != "router_logit_gemm":
        raise RuntimeError("Task 31 candidate used with a non-router workload")

    from sglang.jit_kernel.dsv4.gemm import (
        _ROUTER_PROFILE_ID,
        _linear_bf16_fp32_algo,
        _router_profile,
        _router_tactics,
        router_linear_bf16_fp32,
    )

    m = int(runtime.workload.params["m"])
    if (
        _ROUTER_PROFILE_ID != _PROFILE_ID
        or _router_profile != _PROFILE_ID
        or _linear_bf16_fp32_algo != "cublas"
        or _router_tactics != {m: _SELECTED_TACTIC}
    ):
        raise RuntimeError(
            "Task 31 production router profile/tactic map was not frozen "
            "before SGLang import"
        )
    logits = router_linear_bf16_fp32(inputs["x"], inputs["weight"])
    return runtime.finish_router_result(inputs, logits)
