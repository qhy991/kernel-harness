#!/usr/bin/env python3
"""Capture the exact Task 08 B200 toolchain, artifact, cache, and disk state."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

EXPECTED_HARNESS_BASE = "6b9b44b7667f2cd7132144869075d0477e45e012"
EXPECTED_SGLANG_BASE = "32165c92ec2a80e46db99e27430c4b7554379d9a"
EXPECTED_CUTLASS = "f3fde58372d33e9a5650ba7b80fc48b3b49d40c8"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run(command: list[str], *, cwd: Path | None = None) -> str:
    return subprocess.run(
        command,
        cwd=cwd,
        check=True,
        text=True,
        capture_output=True,
    ).stdout.strip()


def _binary(path: Path) -> dict[str, Any]:
    resolved = path.resolve(strict=True)
    return {
        "path": str(path),
        "resolved": str(resolved),
        "sha256": _sha256(resolved),
        "size_bytes": resolved.stat().st_size,
    }


def _module(module: Any) -> dict[str, Any]:
    path = Path(module.__file__).resolve(strict=True)
    shared_objects = [
        {
            "path": str(item),
            "sha256": _sha256(item),
        }
        for item in sorted(path.parent.rglob("*.so"))
    ]
    return {
        "path": str(path),
        "sha256": _sha256(path),
        "shared_objects": shared_objects,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--harness-root", type=Path, required=True)
    parser.add_argument("--sglang-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--stock-package", type=Path, required=True)
    parser.add_argument("--candidate-package", type=Path, required=True)
    args = parser.parse_args()
    harness = args.harness_root.resolve(strict=True)
    sglang = args.sglang_root.resolve(strict=True)
    cache = args.cache_root.resolve(strict=True)
    stock_package = args.stock_package.resolve(strict=True)
    candidate_package = args.candidate_package.resolve(strict=True)

    import torch
    import triton
    import sgl_kernel
    import sglang as sglang_module
    import deep_gemm as installed_deep_gemm

    physical = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    device = torch.cuda.get_device_properties(0)
    smi_fields = (
        "index,uuid,name,compute_cap,memory.total,driver_version,"
        "pstate,clocks.current.sm,clocks.current.memory"
    )
    smi = _run(
        [
            "nvidia-smi",
            "-i",
            physical,
            f"--query-gpu={smi_fields}",
            "--format=csv,noheader,nounits",
        ]
    )
    cuda_root = Path("/usr/local/cuda").resolve(strict=True)
    nvcc = cuda_root / "bin/nvcc"
    ncu = cuda_root / "bin/ncu"
    nsys = cuda_root / "bin/nsys"
    cmake = Path("/home/qinhaiyan/miniconda3/envs/sglang/bin/cmake")
    ninja = Path("/home/qinhaiyan/miniconda3/envs/sglang/bin/ninja")
    profiler_packages = [
        line
        for line in _run(["dpkg-query", "-W"]).splitlines()
        if any(
            name in line
            for name in (
                "nsight-compute-2026.1.1",
                "nsight-systems-2025.6.3",
                "cuda-nsight-compute-13-2",
                "cuda-nsight-systems-13-2",
            )
        )
    ]
    provenance_path = (
        sglang
        / "third_party/DeepGEMM-GLM52/provenance/bootstrap.json"
    )
    provenance = json.loads(provenance_path.read_text())
    cutlass_version = (
        sglang
        / "third_party/DeepGEMM-GLM52/third-party/cutlass/"
        "include/cutlass/version.h"
    )
    disk = shutil.disk_usage(cache)
    cache_size = int(_run(["du", "-sb", str(cache)]).split()[0])
    harness_head = _run(["git", "rev-parse", "HEAD"], cwd=harness)
    sglang_head = _run(["git", "rev-parse", "HEAD"], cwd=sglang)
    task_artifacts = {
        "current_source_stock_extension": stock_package / "_C.so",
        "task08_candidate_extension": candidate_package / "_C.so",
        "b1_module": cache
        / "cutlass/build/task08_cutlass_b1_d9b3245c300703bb.so",
        "b2_final_cubin": cache
        / (
            "deepgemm/cache/"
            "kernel.sm100_fp8_fp4_gemm_1d1d."
            "291c081d73cb5909e1796691542e8d38/kernel.cubin"
        ),
        "stock_final_cubin": cache
        / (
            "deepgemm/cache/"
            "kernel.sm100_fp8_fp4_gemm_1d1d."
            "8aa34e669a6a31ec3c2facb041e5b0c9/kernel.cubin"
        ),
    }
    artifact_records = {
        name: {
            "path": str(path.resolve(strict=True)),
            "sha256": _sha256(path.resolve(strict=True)),
            "size_bytes": path.stat().st_size,
        }
        for name, path in task_artifacts.items()
    }
    packages = {}
    for name in (
        "torch",
        "triton",
        "sglang",
        "sgl-kernel",
        "sgl-deep-gemm",
    ):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    document = {
        "schema": "task08_environment_v1",
        "passed": (
            physical in {"2", "3"}
            and torch.cuda.device_count() == 1
            and device.major == 10
            and device.minor == 0
            and harness_head == EXPECTED_HARNESS_BASE
            and sglang_head == EXPECTED_SGLANG_BASE
            and provenance["submodules"]["third-party/cutlass"]
            == EXPECTED_CUTLASS
            and disk.free >= 8 * 1024**3
        ),
        "gpu": {
            "physical_index": physical,
            "logical_index": 0,
            "scheduler_candidates": os.environ.get(
                "GLM52_GPU_CANDIDATES", ""
            ),
            "nvidia_smi": smi,
            "name": device.name,
            "capability": [device.major, device.minor],
            "sms": device.multi_processor_count,
            "total_memory_bytes": device.total_memory,
        },
        "repositories": {
            "kernel_harness": {
                "root": str(harness),
                "head": harness_head,
                "expected_base": EXPECTED_HARNESS_BASE,
                "status": _run(
                    ["git", "status", "--short"], cwd=harness
                ).splitlines(),
            },
            "sglang": {
                "root": str(sglang),
                "head": sglang_head,
                "expected_base": EXPECTED_SGLANG_BASE,
                "status": _run(
                    ["git", "status", "--short"], cwd=sglang
                ).splitlines(),
            },
        },
        "toolchain": {
            "python": sys.executable,
            "python_version": sys.version,
            "torch": torch.__version__,
            "torch_cuda_runtime": torch.version.cuda,
            "triton": triton.__version__,
            "packages": packages,
            "cuda_root": str(cuda_root),
            "cuda_version_json": json.loads(
                (cuda_root / "version.json").read_text()
            ),
            "nvcc": {
                **_binary(nvcc),
                "version_output": _run([str(nvcc), "--version"]),
            },
            # The campaign had no concrete profiler question after paired
            # timing, so NCU/Nsys are identified without executing either.
            "ncu": _binary(ncu),
            "nsys": _binary(nsys),
            "profiler_packages": profiler_packages,
            "profiler_executed": False,
            "profiler_nonexecution_reason": (
                "paired timing already gave a decisive mandatory-leaf veto; "
                "no concrete profiler question remained"
            ),
            "cmake": {
                **_binary(cmake),
                "version_output": _run([str(cmake), "--version"]),
            },
            "ninja": {
                **_binary(ninja),
                "version_output": _run([str(ninja), "--version"]),
            },
        },
        "modules": {
            "sglang": _module(sglang_module),
            "sgl_kernel": _module(sgl_kernel),
            "installed_deep_gemm": _module(installed_deep_gemm),
        },
        "deepgemm_and_cutlass": {
            "provenance_path": str(provenance_path),
            "provenance_sha256": _sha256(provenance_path),
            "provenance": provenance,
            "cutlass_expected_commit": EXPECTED_CUTLASS,
            "cutlass_version_header": str(cutlass_version),
            "cutlass_version_header_sha256": _sha256(cutlass_version),
            "cutlass_version": "4.2.1",
        },
        "task_artifacts": artifact_records,
        "cache_and_disk": {
            "cache_root": str(cache),
            "cache_size_bytes": cache_size,
            "filesystem_total_bytes": disk.total,
            "filesystem_used_bytes": disk.used,
            "filesystem_free_bytes": disk.free,
            "minimum_free_bytes": 8 * 1024**3,
            "resource_guard_passed": disk.free >= 8 * 1024**3,
            "environment": {
                name: os.environ.get(name, "")
                for name in (
                    "DG_JIT_CACHE_DIR",
                    "SGLANG_DG_CACHE_DIR",
                    "TRITON_CACHE_DIR",
                    "TORCH_EXTENSIONS_DIR",
                    "CUDA_CACHE_PATH",
                    "XDG_CACHE_HOME",
                )
            },
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "passed": document["passed"],
                "physical_gpu": physical,
                "device": device.name,
                "capability": [device.major, device.minor],
                "driver_and_clocks": smi,
                "harness_head": harness_head,
                "sglang_head": sglang_head,
                "cutlass": EXPECTED_CUTLASS,
                "cache_size_bytes": cache_size,
                "disk_free_bytes": disk.free,
                "profiler_executed": False,
            },
            sort_keys=True,
        )
    )
    return 0 if document["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
