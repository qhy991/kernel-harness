"""Load the Task-07 DeepGEMM build beside the installed stock package."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType


REPO_ROOT = Path(__file__).resolve().parents[2]
SGLANG_ROOT = Path(
    os.environ.get("SGLANG_ROOT", REPO_ROOT.parent / "sglang")
).resolve()
DEEP_GEMM_ROOT = SGLANG_ROOT / "third_party" / "DeepGEMM-GLM52"
STAGED_PACKAGE = DEEP_GEMM_ROOT / "build" / "deep_gemm"
STAGED_INIT = STAGED_PACKAGE / "__init__.py"
STAGED_EXTENSION = STAGED_PACKAGE / "_C.so"
MODULE_NAME = "_task07_staged_deep_gemm"

SOURCE_ARTIFACTS = (
    Path(__file__).resolve(),
    STAGED_EXTENSION,
    DEEP_GEMM_ROOT / "csrc" / "apis" / "gemm.hpp",
    DEEP_GEMM_ROOT
    / "csrc"
    / "jit_kernels"
    / "impls"
    / "sm100_fp8_fp4_gemm_1d1d.hpp",
    DEEP_GEMM_ROOT / "csrc" / "tvm_ffi_api.cpp",
    DEEP_GEMM_ROOT
    / "deep_gemm"
    / "include"
    / "deep_gemm"
    / "epilogue"
    / "sm100_store_cd_swap_ab.cuh",
    DEEP_GEMM_ROOT
    / "deep_gemm"
    / "include"
    / "deep_gemm"
    / "impls"
    / "sm100_fp8_fp4_gemm_1d1d.cuh",
    DEEP_GEMM_ROOT / "sgl_deep_gemm" / "__init__.py",
    DEEP_GEMM_ROOT
    / "third-party"
    / "cutlass"
    / "include"
    / "cutlass"
    / "version.h",
)


def artifact_paths() -> tuple[str, ...]:
    return tuple(str(path) for path in SOURCE_ARTIFACTS)


def load_task07_deep_gemm() -> ModuleType:
    existing = sys.modules.get(MODULE_NAME)
    if existing is not None:
        return existing
    for required in (STAGED_INIT, STAGED_EXTENSION):
        if not required.is_file():
            raise FileNotFoundError(
                f"Task 07 staged DeepGEMM artifact is missing: {required}"
            )
    spec = importlib.util.spec_from_file_location(
        MODULE_NAME,
        STAGED_INIT,
        submodule_search_locations=[str(STAGED_PACKAGE)],
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load Task 07 package from {STAGED_INIT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[MODULE_NAME] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(MODULE_NAME, None)
        raise
    return module
