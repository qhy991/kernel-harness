#!/usr/bin/env python3
"""Build Task 08's explicit DeepGEMM API into a task-local staged package."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path
from typing import Any

EXPECTED_SGLANG_HEAD = "32165c92ec2a80e46db99e27430c4b7554379d9a"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run(*args: str, cwd: Path) -> str:
    return subprocess.run(
        args,
        cwd=cwd,
        check=True,
        text=True,
        capture_output=True,
    ).stdout.strip()


def _source_artifacts(root: Path) -> tuple[Path, ...]:
    return (
        root / "csrc/apis/gemm.hpp",
        root / "csrc/jit_kernels/impls/sm100_fp8_fp4_gemm_1d1d.hpp",
        root / "csrc/tvm_ffi_api.cpp",
        root
        / "deep_gemm/include/deep_gemm/epilogue/"
        "sm100_store_cd_swap_ab.cuh",
        root
        / "deep_gemm/include/deep_gemm/impls/"
        "sm100_fp8_fp4_gemm_1d1d.cuh",
        root / "sgl_deep_gemm/__init__.py",
        root / "sgl_deep_gemm/cuda_helpers.py",
        root / "sgl_deep_gemm/VERSION",
        Path(__file__).resolve(),
    )


def _load_cuda_helpers(root: Path) -> Any:
    path = root / "sgl_deep_gemm/cuda_helpers.py"
    spec = importlib.util.spec_from_file_location(
        "_task08_deep_gemm_cuda_helpers",
        path,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load CUDA helpers from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _stage_package(root: Path, package: Path) -> None:
    package.mkdir(parents=True, exist_ok=True)
    shutil.copy2(root / "sgl_deep_gemm/__init__.py", package / "__init__.py")
    shutil.copy2(
        root / "sgl_deep_gemm/cuda_helpers.py",
        package / "cuda_helpers.py",
    )
    shutil.copy2(root / "sgl_deep_gemm/VERSION", package / "VERSION")
    for subdirectory in ("utils", "testing", "legacy", "mega"):
        shutil.copytree(
            root / "deep_gemm" / subdirectory,
            package / subdirectory,
            dirs_exist_ok=True,
        )
    include = package / "include"
    shutil.copytree(
        root / "deep_gemm/include/deep_gemm",
        include / "deep_gemm",
        dirs_exist_ok=True,
    )
    shutil.copytree(
        root / "third-party/cutlass/include/cute",
        include / "cute",
        dirs_exist_ok=True,
    )
    shutil.copytree(
        root / "third-party/cutlass/include/cutlass",
        include / "cutlass",
        dirs_exist_ok=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sglang-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    import torch
    import tvm_ffi.cpp

    sglang = args.sglang_root.resolve(strict=True)
    root = (sglang / "third_party/DeepGEMM-GLM52").resolve(strict=True)
    head = _run("git", "rev-parse", "HEAD", cwd=sglang)
    if head != EXPECTED_SGLANG_HEAD:
        raise RuntimeError(
            f"Task08 requires SGLang {EXPECTED_SGLANG_HEAD}, found {head}"
        )

    artifacts = _source_artifacts(root)
    missing = [str(path) for path in artifacts if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing Task08 source artifacts: {missing}")
    source_hashes = {str(path): _sha256(path) for path in artifacts}
    fingerprint = hashlib.sha256(
        json.dumps(
            source_hashes,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        + b"\0sm100a-tvm-ffi"
    ).hexdigest()
    stage = args.output_dir.resolve() / fingerprint[:16]
    package = stage / "deep_gemm"
    extension = package / "_C.so"
    manifest_path = stage / "build_manifest.json"

    if extension.is_file() and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        if (
            manifest.get("build_fingerprint") == fingerprint
            and manifest.get("extension_sha256") == _sha256(extension)
        ):
            print(json.dumps(manifest, sort_keys=True))
            return 0

    _stage_package(root, package)
    helpers = _load_cuda_helpers(root)
    cuda_home = Path(helpers.find_cuda_home()).resolve(strict=True)
    os.environ.setdefault(
        "TVM_FFI_CUDA_ARCH_LIST",
        helpers.get_cuda_arch(),
    )
    cxx_abi = int(torch.compiled_with_cxx11_abi())
    extra_cflags = [
        "-std=c++17",
        "-O3",
        "-fPIC",
        "-Wno-psabi",
        "-Wno-deprecated-declarations",
        f"-D_GLIBCXX_USE_CXX11_ABI={cxx_abi}",
    ]
    if int(os.environ.get("DG_JIT_USE_RUNTIME_API", "0")):
        extra_cflags.append("-DDG_JIT_USE_RUNTIME_API")

    torch_dir = Path(torch.__file__).resolve().parent
    extra_include_paths = [
        str(cuda_home / "include"),
        sysconfig.get_path("include"),
        str(torch_dir / "include"),
        str(torch_dir / "include/torch/csrc/api/include"),
        str(root / "deep_gemm/include"),
        str(root / "third-party/cutlass/include"),
        str(root / "third-party/fmt/include"),
    ]
    cccl = cuda_home / "include/cccl"
    if cccl.exists():
        extra_include_paths.append(str(cccl))
    extra_ldflags = [
        f"-L{cuda_home / 'lib64'}",
        f"-L{torch_dir / 'lib'}",
        "-lcudart",
        "-lnvrtc",
        "-lcublasLt",
        "-lcublas",
        "-ltorch",
        "-ltorch_cpu",
        "-lc10",
        "-lc10_cuda",
        "-ltorch_cuda",
    ]
    build_dir = stage / "_C_build"
    build_dir.mkdir(parents=True, exist_ok=True)
    library = Path(
        tvm_ffi.cpp.build(
            name="_C",
            cpp_files=[str(root / "csrc/tvm_ffi_api.cpp")],
            extra_cflags=extra_cflags,
            extra_ldflags=extra_ldflags,
            extra_include_paths=extra_include_paths,
            build_directory=str(build_dir),
        )
    ).resolve(strict=True)
    shutil.copy2(library, extension)

    manifest = {
        "schema": "task08_deep_gemm_build_v1",
        "build_fingerprint": fingerprint,
        "sglang_head": head,
        "sglang_root": str(sglang),
        "deep_gemm_root": str(root),
        "package": str(package),
        "extension": str(extension),
        "extension_sha256": _sha256(extension),
        "source_hashes": source_hashes,
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cuda_home": str(cuda_home),
        "tvm_ffi_cuda_arch_list": os.environ["TVM_FFI_CUDA_ARCH_LIST"],
        "cxx11_abi": cxx_abi,
        "extra_cflags": extra_cflags,
        "extra_include_paths": extra_include_paths,
        "extra_ldflags": extra_ldflags,
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(manifest, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
