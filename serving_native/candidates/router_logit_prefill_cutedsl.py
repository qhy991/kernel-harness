"""Task 33 exact CuTe-DSL prefill-router candidate adapter."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from serving_native.package_provenance import distribution_tree_record

CANDIDATE_IDENTITY = "glm52_router_logit_prefill_cutedsl_fp32_v2"
DECLARED_FALLBACK = False
_KERNEL_HARNESS_ROOT = Path(__file__).resolve().parents[2]
_SGLANG_ROOT = Path(
    os.environ.get("SGLANG_ROOT", _KERNEL_HARNESS_ROOT.parent / "sglang")
).resolve()
ARTIFACT_PATHS = (
    str(
        _SGLANG_ROOT
        / "python/sglang/jit_kernel/cutedsl_glm52_router_logit_gemm_prefill.py"
    ),
    str(
        _SGLANG_ROOT
        / "python/sglang/jit_kernel/cutedsl_glm52_router_logit_gemm.py"
    ),
    str(_SGLANG_ROOT / "python/sglang/jit_kernel/cutedsl_bf16_gemm.py"),
    str(_SGLANG_ROOT / "python/sglang/jit_kernel/dsv4/gemm.py"),
    str(_SGLANG_ROOT / "python/sglang/srt/models/deepseek_v2.py"),
    str(_SGLANG_ROOT / "python/pyproject.toml"),
    str(_KERNEL_HARNESS_ROOT / "serving_native/package_provenance.py"),
)
_SELECTED_TACTIC = os.environ.get("TASK33_ROUTER_TACTIC")
if _SELECTED_TACTIC not in ("A", "B", "C", "D"):
    raise RuntimeError("TASK33_ROUTER_TACTIC must explicitly select A, B, C, or D")
_PROFILE_ID = "task33-b200-cublas-prefill-v1"
_LAUNCH_BACKEND = os.environ.get("TASK33_ROUTER_LAUNCH")
if _LAUNCH_BACKEND not in ("driver", "tvmffi"):
    raise RuntimeError(
        "TASK33_ROUTER_LAUNCH must explicitly select driver or tvmffi"
    )
if "sglang.jit_kernel.dsv4.gemm" in sys.modules:
    raise RuntimeError("Task 33 candidate was loaded after SGLang router import")
_profile_variable = "SGLANG_GLM52_ROUTER_LOGIT_GEMM_PROFILE"
_tactics_variable = "SGLANG_GLM52_ROUTER_LOGIT_GEMM_TACTICS"
for name, expected in (
    (_profile_variable, _PROFILE_ID),
    (_tactics_variable, f"m4096={_SELECTED_TACTIC}"),
    ("SGLANG_GLM52_ROUTER_PREFILL_LAUNCH", _LAUNCH_BACKEND),
    (
        "CUTE_DSL_ENABLE_TVM_FFI",
        "1" if _LAUNCH_BACKEND == "tvmffi" else "0",
    ),
    (
        "CUTE_EXPERIMENTAL_DSL_ENABLE_TVM_FFI",
        "1" if _LAUNCH_BACKEND == "tvmffi" else "0",
    ),
):
    existing = os.environ.get(name)
    if existing not in (None, expected):
        raise RuntimeError(f"Task 33 refuses conflicting {name}={existing!r}")
    os.environ[name] = expected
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
    name: distribution_tree_record(name)
    for name in _EXPECTED_DISTRIBUTION_TREES
}
if _DISTRIBUTION_TREES != _EXPECTED_DISTRIBUTION_TREES:
    raise RuntimeError(
        "Task 33 JIT distribution-tree identity mismatch: "
        f"expected {_EXPECTED_DISTRIBUTION_TREES}, found {_DISTRIBUTION_TREES}"
    )
CANDIDATE_CONFIGURATION = {
    "tactic": _SELECTED_TACTIC,
    "launch_backend": _LAUNCH_BACKEND,
    "stock_algorithm": "cublas",
    "distribution_trees": _DISTRIBUTION_TREES,
}


def run(inputs, runtime):
    if (
        runtime.workload.family != "router_logit_gemm"
        or runtime.workload.phase != "prefill"
        or int(runtime.workload.params["m"]) != 4096
    ):
        raise RuntimeError("Task 33 candidate used with a non-prefill router workload")

    from sglang.jit_kernel.dsv4.gemm import (
        _ROUTER_PREFILL_PROFILE_ID,
        _linear_bf16_fp32_algo,
        _router_profile,
        _router_tactics,
        router_linear_bf16_fp32,
    )

    if (
        _ROUTER_PREFILL_PROFILE_ID != _PROFILE_ID
        or _router_profile != _PROFILE_ID
        or _linear_bf16_fp32_algo != "cublas"
        or _router_tactics != {4096: _SELECTED_TACTIC}
    ):
        raise RuntimeError(
            "Task 33 production router profile/tactic map was not frozen "
            "before SGLang import"
        )
    logits = router_linear_bf16_fp32(inputs["x"], inputs["weight"])
    return runtime.finish_router_result(inputs, logits)
