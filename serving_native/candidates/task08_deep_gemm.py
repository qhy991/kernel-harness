"""Load Task 08's task-local DeepGEMM build beside the stock package."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SGLANG_ROOT = Path(
    os.environ.get("SGLANG_ROOT", REPO_ROOT.parent / "sglang")
).resolve()
DEEP_GEMM_ROOT = SGLANG_ROOT / "third_party/DeepGEMM-GLM52"
MODULE_NAME = "_task08_staged_deep_gemm"
EXPECTED_SGLANG_HEAD = "32165c92ec2a80e46db99e27430c4b7554379d9a"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _package() -> Path:
    configured = os.environ.get("TASK08_DEEPGEMM_PACKAGE")
    if not configured:
        raise RuntimeError(
            "TASK08_DEEPGEMM_PACKAGE must name the task-local package emitted "
            "by serving_native/task08_build_deep_gemm.py"
        )
    return Path(configured).resolve(strict=True)


def build_metadata() -> dict[str, Any]:
    package = _package()
    manifest_path = package.parent / "build_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"missing Task08 build manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    extension = package / "_C.so"
    if (
        manifest.get("schema") != "task08_deep_gemm_build_v1"
        or manifest.get("sglang_head") != EXPECTED_SGLANG_HEAD
        or Path(manifest.get("package", "")).resolve() != package
        or not extension.is_file()
        or manifest.get("extension_sha256") != _sha256(extension)
    ):
        raise RuntimeError("Task08 staged DeepGEMM manifest failed validation")
    return manifest


def source_artifacts() -> tuple[Path, ...]:
    return (
        Path(__file__).resolve(),
        DEEP_GEMM_ROOT / "csrc/apis/gemm.hpp",
        DEEP_GEMM_ROOT
        / "csrc/jit_kernels/impls/sm100_fp8_fp4_gemm_1d1d.hpp",
        DEEP_GEMM_ROOT / "csrc/tvm_ffi_api.cpp",
        DEEP_GEMM_ROOT
        / "deep_gemm/include/deep_gemm/epilogue/"
        "sm100_store_cd_swap_ab.cuh",
        DEEP_GEMM_ROOT
        / "deep_gemm/include/deep_gemm/impls/"
        "sm100_fp8_fp4_gemm_1d1d.cuh",
        DEEP_GEMM_ROOT / "sgl_deep_gemm/__init__.py",
    )


def load_task08_deep_gemm() -> ModuleType:
    existing = sys.modules.get(MODULE_NAME)
    if existing is not None:
        return existing
    package = _package()
    build_metadata()
    init = package / "__init__.py"
    extension = package / "_C.so"
    for required in (init, extension):
        if not required.is_file():
            raise FileNotFoundError(
                f"Task08 staged DeepGEMM artifact is missing: {required}"
            )
    spec = importlib.util.spec_from_file_location(
        MODULE_NAME,
        init,
        submodule_search_locations=[str(package)],
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load Task08 package from {init}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[MODULE_NAME] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(MODULE_NAME, None)
        raise
    return module


DEEP_GEMM = load_task08_deep_gemm()
BUILD_METADATA = build_metadata()
