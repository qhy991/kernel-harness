"""Import-time builder for Task 02's bounded CUTLASS 4.2.1 B1 portfolio."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

EXPECTED_CUTLASS_VERSION = (4, 2, 1)
EXPECTED_SGLANG_HEAD = "57ea0e8dd98b90d9cf33098b11316ba7f5628bdf"
SOURCE = Path(__file__).with_name("task02_cutlass_packed_k128.cu")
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


def _validate_cutlass(cutlass: Path) -> dict[str, Any]:
    version_header = cutlass / "include/cutlass/version.h"
    text = version_header.read_text()
    expected_macros = (
        "#define CUTLASS_MAJOR 4",
        "#define CUTLASS_MINOR 2",
        "#define CUTLASS_PATCH 1",
    )
    if not all(item in text for item in expected_macros):
        raise RuntimeError("Task02 B1 requires the pinned CUTLASS 4.2.1 headers")
    required = (
        "include/cutlass/gemm/collective/"
        "sm100_blockscaled_mma_warpspecialized.hpp",
        "include/cute/atom/mma_traits_sm100.hpp",
        "include/cute/arch/copy_sm100.hpp",
        "tools/util/include/cutlass/util/packed_stride.hpp",
    )
    artifacts = {}
    for relative in required:
        path = cutlass / relative
        if not path.is_file():
            raise RuntimeError(f"missing Task02 B1 CUTLASS artifact: {path}")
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
    cache_root = Path(
        os.environ.get(
            "TASK02_CUTLASS_CACHE_DIR",
            Path(
                os.environ.get(
                    "TORCH_EXTENSIONS_DIR",
                    harness / ".task02_torch_extensions",
                )
            )
            / "task02_cutlass_b1",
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
        + b"\0sm_100a+compute_100a"
    ).hexdigest()
    module_name = f"task02_cutlass_b1_{build_fingerprint[:16]}"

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
    _METADATA = {
        "schema": "task02_cutlass_b1_build_v1",
        "source": str(SOURCE),
        "source_sha256": source_sha,
        "builder_sha256": builder_sha,
        "build_fingerprint": build_fingerprint,
        "module_name": module_name,
        "module_path": str(Path(_MODULE.__file__).resolve()),
        "module_sha256": _sha256(Path(_MODULE.__file__).resolve()),
        "cutlass": cutlass_record,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "sglang_root": str(sglang),
        "expected_sglang_head": EXPECTED_SGLANG_HEAD,
        "cache_root": str(cache_root),
        "build_dir": str(build_dir),
        "portfolio": {
            "per_cta_tiles": [[128, 128, 128], [128, 256, 128]],
            "overall_two_cta_tiles": [[256, 128, 128], [256, 256, 128]],
            "cluster": [2, 1, 1],
            "tail_strategy": (
                "TMA zero-fill final 64 A rows; neutral invalid scale; "
                "predicated direct BF16 store"
            ),
            "scale_abi": "production packed int32 UE8M0 K128",
            "scale_workspace": False,
            "physical_transpose": False,
        },
    }
    manifest = cache_root / "build_manifest.json"
    manifest.write_text(json.dumps(_METADATA, indent=2, sort_keys=True) + "\n")
    return _MODULE, _METADATA


MODULE, BUILD_METADATA = load_module()
