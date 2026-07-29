"""Import-time builder for Task 04's bounded CUTLASS 4.2.1 B1 portfolio."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any

EXPECTED_CUTLASS_VERSION = (4, 2, 1)
EXPECTED_SGLANG_HEAD = "7ab48410199c87abd78bc6761d495bcc835069c9"
SOURCE = Path(__file__).with_name("task04_cutlass_packed_k128.cu")
_MODULE: Any | None = None
_METADATA: dict[str, Any] | None = None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _roots() -> tuple[Path, Path, Path]:
    harness = Path(__file__).resolve().parents[2]
    sglang = Path(
        os.environ.get("SGLANG_ROOT", harness.parent / "sglang")
    ).resolve()
    cutlass = (
        sglang
        / "third_party"
        / "DeepGEMM-GLM52"
        / "third-party"
        / "cutlass"
    )
    return harness, sglang, cutlass


def _git_head(repository: Path) -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _validate_cutlass(cutlass: Path) -> dict[str, Any]:
    version_header = cutlass / "include/cutlass/version.h"
    text = version_header.read_text()
    expected_macros = (
        "#define CUTLASS_MAJOR 4",
        "#define CUTLASS_MINOR 2",
        "#define CUTLASS_PATCH 1",
    )
    if not all(item in text for item in expected_macros):
        raise RuntimeError("Task 04 B1 requires pinned CUTLASS 4.2.1 headers")
    required = (
        "include/cutlass/gemm/collective/"
        "sm100_blockscaled_mma_warpspecialized.hpp",
        "include/cute/atom/mma_traits_sm100.hpp",
        "include/cute/arch/copy_sm100.hpp",
        "include/cutlass/detail/sm100_blockscaled_layout.hpp",
        "tools/util/include/cutlass/util/packed_stride.hpp",
        "examples/81_blackwell_gemm_blockwise/"
        "81_blackwell_gemm_blockwise.cu",
    )
    artifacts = {}
    for relative in required:
        path = cutlass / relative
        if not path.is_file():
            raise RuntimeError(f"missing Task 04 B1 CUTLASS artifact: {path}")
        artifacts[relative] = _sha256(path)
    return {
        "version": ".".join(map(str, EXPECTED_CUTLASS_VERSION)),
        "root": str(cutlass),
        "version_header_sha256": _sha256(version_header),
        "required_artifacts": artifacts,
    }


def load_module() -> tuple[Any, dict[str, Any]]:
    global _MODULE, _METADATA
    if _MODULE is not None and _METADATA is not None:
        return _MODULE, _METADATA

    import torch
    from torch.utils.cpp_extension import load

    harness, sglang, cutlass = _roots()
    sglang_head = _git_head(sglang)
    if sglang_head != EXPECTED_SGLANG_HEAD:
        raise RuntimeError(
            "Task 04 B1 SGLang source identity drift: "
            f"{sglang_head} != {EXPECTED_SGLANG_HEAD}"
        )
    cache_root = Path(
        os.environ.get(
            "TASK04_CUTLASS_CACHE_DIR",
            Path(
                os.environ.get(
                    "TORCH_EXTENSIONS_DIR",
                    harness / ".task04_torch_extensions",
                )
            )
            / "task04_cutlass_b1",
        )
    ).resolve()
    build_dir = cache_root / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    cutlass_record = _validate_cutlass(cutlass)
    source_sha = _sha256(SOURCE)
    builder_sha = _sha256(Path(__file__).resolve())
    build_fingerprint = hashlib.sha256(
        bytes.fromhex(source_sha)
        + bytes.fromhex(builder_sha)
        + bytes.fromhex(sglang_head)
        + b"\0sm_100a+compute_100a"
    ).hexdigest()
    module_name = f"task04_cutlass_b1_{build_fingerprint[:16]}"

    _MODULE = load(
        name=module_name,
        sources=[str(SOURCE)],
        extra_include_paths=[
            str(cutlass / "include"),
            str(cutlass / "tools/util/include"),
        ],
        extra_cflags=["-O3", "-std=c++17"],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++17",
            "--expt-relaxed-constexpr",
            "--expt-extended-lambda",
            "-gencode=arch=compute_100a,code=sm_100a",
            "-gencode=arch=compute_100a,code=compute_100a",
            "-lineinfo",
        ],
        build_directory=str(build_dir),
        with_cuda=True,
        verbose=True,
    )
    module_path = Path(_MODULE.__file__).resolve()
    _METADATA = {
        "schema": "task04_cutlass_b1_build_v1",
        "source": str(SOURCE),
        "source_sha256": source_sha,
        "builder_sha256": builder_sha,
        "build_fingerprint": build_fingerprint,
        "module_name": module_name,
        "module_path": str(module_path),
        "module_sha256": _sha256(module_path),
        "cutlass": cutlass_record,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "sglang_root": str(sglang),
        "sglang_head": sglang_head,
        "expected_sglang_head": EXPECTED_SGLANG_HEAD,
        "cache_root": str(cache_root),
        "build_dir": str(build_dir),
        "portfolio": {
            "physical_shape_mnk": [4096, 16384, 2048],
            "variants": {
                "direct_128": {
                    "formulation": "C=X*W^T",
                    "per_cta_tile": [128, 128, 128],
                    "overall_two_cta_tile": [256, 128, 128],
                },
                "direct_256": {
                    "formulation": "C=X*W^T",
                    "per_cta_tile": [128, 256, 128],
                    "overall_two_cta_tile": [256, 256, 128],
                },
                "transpose_128": {
                    "formulation": "C^T=W*X^T",
                    "per_cta_tile": [128, 128, 128],
                    "overall_two_cta_tile": [256, 128, 128],
                },
            },
            "cluster": [2, 1, 1],
            "tail_strategy": "no M/N/K tails at the retained shape",
            "scale_abi": "production packed int32 UE8M0 K128",
            "scale_workspace": False,
            "physical_transpose": False,
            "output_copy": False,
            "external_workspace": False,
        },
    }
    manifest = cache_root / "build_manifest.json"
    manifest.write_text(json.dumps(_METADATA, indent=2, sort_keys=True) + "\n")
    return _MODULE, _METADATA


MODULE, BUILD_METADATA = load_module()
