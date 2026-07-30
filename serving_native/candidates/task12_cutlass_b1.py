"""Import-time builder for Task 12's bounded CUTLASS 4.2.1 B1 portfolio.

The kernel source is a mechanically narrowed continuation of the audited Task
04 two-SM packed-UE8M0 implementation.  Its exact Git blob is pinned, read
without checking out or modifying the historical branch, and transformed only
at the physical N constant and task namespace/diagnostics.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any

BASE_REVISION = "c3f1c2b0a19cdb8d34981d70744b9ed5dae635d5"
BASE_PATH = "serving_native/candidates/task04_cutlass_packed_k128.cu"
BASE_BLOB = "8811f5a9de0a4d4cd1848a9ad7be5e5582fc56cc"
BASE_SHA256 = (
    "3a3bdb4f510db9e483dd9f10efe08175e8e017c0b235c9c58a9d36746f106e62"
)
EXPECTED_CUTLASS_ARTIFACTS = {
    "include/cutlass/version.h": (
        "471048c340f3a7d8b2bc1618919fd4368c05f357755e2445c34fda652182783d"
    ),
    "include/cutlass/gemm/collective/"
    "sm100_blockscaled_mma_warpspecialized.hpp": (
        "6ff8e3a43b8cd560db7b332e45c3236adcbaa98bcdafe45544dcc59e62dbc3ed"
    ),
    "include/cute/atom/mma_traits_sm100.hpp": (
        "06f6ac58f8e3672b9b41bcb47e2e47c78bb8ddb2a26c68d5fb584dfc64f12631"
    ),
    "include/cute/arch/copy_sm100.hpp": (
        "43f813e1e4541bc682112e7791a9e38d44cabbbd90875858d249b9c79df4c50e"
    ),
    "include/cutlass/detail/sm100_blockscaled_layout.hpp": (
        "c7afc5429445cffa7457b8d6cb0ef5b696635265340da2500aa926073ed77fc0"
    ),
    "tools/util/include/cutlass/util/packed_stride.hpp": (
        "ca7f6b722a87848a53730cf8049991dcd781a5d79b37d7cda683ab6367710650"
    ),
}

_MODULE: Any | None = None
_METADATA: dict[str, Any] | None = None


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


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


def _base_source(harness: Path) -> bytes:
    resolved_blob = subprocess.run(
        ["git", "rev-parse", f"{BASE_REVISION}:{BASE_PATH}"],
        cwd=harness,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if resolved_blob != BASE_BLOB:
        raise RuntimeError(
            f"Task 12 base blob drift: {resolved_blob} != {BASE_BLOB}"
        )
    source = subprocess.run(
        ["git", "cat-file", "blob", BASE_BLOB],
        cwd=harness,
        check=True,
        capture_output=True,
    ).stdout
    if _sha256_bytes(source) != BASE_SHA256:
        raise RuntimeError("Task 12 base CUTLASS source SHA256 mismatch")
    return source


def _task12_source(base: bytes) -> bytes:
    text = base.decode()
    expected_counts = {
        "16384": 3,
        "task04": 5,
        "Task 04": 3,
    }
    for needle, count in expected_counts.items():
        if text.count(needle) != count:
            raise RuntimeError(
                f"Task 12 source transform anchor {needle!r} "
                f"count {text.count(needle)} != {count}"
            )
    transformed = (
        text.replace("16384", "4096")
        .replace("task04", "task12")
        .replace("Task 04", "Task 12")
    )
    if (
        "constexpr int kPhysicalN = 4096;" not in transformed
        or "namespace task12" not in transformed
        or "16384" in transformed
        or "task04" in transformed
        or "Task 04" in transformed
    ):
        raise RuntimeError("Task 12 source transform failed closed")
    return transformed.encode()


def _validate_cutlass(cutlass: Path) -> dict[str, Any]:
    artifacts: dict[str, str] = {}
    for relative, expected in EXPECTED_CUTLASS_ARTIFACTS.items():
        path = cutlass / relative
        if not path.is_file():
            raise RuntimeError(f"missing CUTLASS artifact: {path}")
        actual = _sha256(path)
        if actual != expected:
            raise RuntimeError(
                f"CUTLASS artifact drift for {relative}: "
                f"{actual} != {expected}"
            )
        artifacts[relative] = actual
    version_text = (cutlass / "include/cutlass/version.h").read_text()
    for macro in (
        "#define CUTLASS_MAJOR 4",
        "#define CUTLASS_MINOR 2",
        "#define CUTLASS_PATCH 1",
    ):
        if macro not in version_text:
            raise RuntimeError("Task 12 requires CUTLASS 4.2.1")
    return {
        "version": "4.2.1",
        "root": str(cutlass),
        "artifacts": artifacts,
    }


def load_module() -> tuple[Any, dict[str, Any]]:
    global _MODULE, _METADATA
    if _MODULE is not None and _METADATA is not None:
        return _MODULE, _METADATA

    import torch
    from torch.utils.cpp_extension import load

    harness, sglang, cutlass = _roots()
    cutlass_record = _validate_cutlass(cutlass)
    base = _base_source(harness)
    generated = _task12_source(base)
    builder_path = Path(__file__).resolve()
    fingerprint = hashlib.sha256(
        generated
        + bytes.fromhex(_sha256(builder_path))
        + json.dumps(
            cutlass_record["artifacts"], sort_keys=True
        ).encode()
        + b"\0sm_100a+compute_100a"
    ).hexdigest()
    cache_root = Path(
        os.environ.get(
            "TASK12_CUTLASS_CACHE_DIR",
            Path(
                os.environ.get(
                    "TORCH_EXTENSIONS_DIR",
                    harness / ".task12_torch_extensions",
                )
            )
            / "task12_cutlass_b1",
        )
    ).resolve()
    source_dir = cache_root / "source"
    build_dir = cache_root / "build"
    source_dir.mkdir(parents=True, exist_ok=True)
    build_dir.mkdir(parents=True, exist_ok=True)
    generated_path = source_dir / (
        f"task12_cutlass_packed_k128_{fingerprint[:16]}.cu"
    )
    if generated_path.exists():
        if generated_path.read_bytes() != generated:
            raise RuntimeError("sealed Task 12 generated source drift")
    else:
        generated_path.write_bytes(generated)

    module_name = f"task12_cutlass_b1_{fingerprint[:16]}"
    _MODULE = load(
        name=module_name,
        sources=[str(generated_path)],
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
        "schema": "task12_cutlass_b1_build_v1",
        "build_fingerprint": fingerprint,
        "module_name": module_name,
        "module_path": str(module_path),
        "module_sha256": _sha256(module_path),
        "generated_source": str(generated_path),
        "generated_source_sha256": _sha256(generated_path),
        "builder": str(builder_path),
        "builder_sha256": _sha256(builder_path),
        "historical_base": {
            "revision": BASE_REVISION,
            "path": BASE_PATH,
            "blob": BASE_BLOB,
            "sha256": BASE_SHA256,
            "transform": [
                "physical N 16384 -> 4096",
                "task04 namespace/diagnostics -> task12",
            ],
        },
        "cutlass": cutlass_record,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "sglang_root": str(sglang),
        "cache_root": str(cache_root),
        "build_dir": str(build_dir),
        "portfolio": {
            "physical_shape_mnk": [4096, 4096, 2048],
            "variants": {
                "direct_128": {
                    "formulation": "C=X*W^T",
                    "per_cta_tile": [128, 128, 128],
                    "two_cta_tile": [256, 128, 128],
                },
                "direct_256": {
                    "formulation": "C=X*W^T",
                    "per_cta_tile": [128, 256, 128],
                    "two_cta_tile": [256, 256, 128],
                },
                "transpose_128": {
                    "formulation": "C^T=W*X^T",
                    "per_cta_tile": [128, 128, 128],
                    "two_cta_tile": [256, 128, 128],
                },
            },
            "cluster": [2, 1, 1],
            "scale_abi": "production packed int32 UE8M0 K128",
            "scale_workspace": False,
            "physical_transpose": False,
            "output_copy": False,
            "external_workspace": False,
        },
    }
    manifest = cache_root / "build_manifest.json"
    manifest.write_text(json.dumps(_METADATA, indent=2, sort_keys=True) + "\n")
    _METADATA["manifest"] = str(manifest)
    return _MODULE, _METADATA


MODULE, BUILD_METADATA = load_module()
