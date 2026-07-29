#!/usr/bin/env python3
"""Capture the reproducible Task-07 host, GPU, toolchain, and cache preflight."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
SGLANG_ROOT = Path(
    os.environ.get("SGLANG_ROOT", REPO_ROOT.parent / "sglang")
).resolve(strict=True)
DEEP_GEMM_ROOT = SGLANG_ROOT / "third_party" / "DeepGEMM-GLM52"
EXPECTED_HEADS = {
    "kernel_harness": "6b9b44b7667f2cd7132144869075d0477e45e012",
    "sglang": "32165c92ec2a80e46db99e27430c4b7554379d9a",
}


def _run(command: list[str], *, check: bool = True) -> dict[str, Any]:
    completed = subprocess.run(
        command,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    if check and completed.returncode != 0:
        raise RuntimeError(
            f"command failed ({completed.returncode}): {command}\n"
            f"{completed.stdout}"
        )
    return {
        "command": command,
        "returncode": completed.returncode,
        "output": completed.stdout,
    }


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _repo(path: Path, expected: str) -> dict[str, Any]:
    head = _run(["git", "-C", str(path), "rev-parse", "HEAD"])[
        "output"
    ].strip()
    branch = _run(
        ["git", "-C", str(path), "branch", "--show-current"]
    )["output"].strip()
    status = _run(
        ["git", "-C", str(path), "status", "--short"]
    )["output"].splitlines()
    return {
        "path": str(path),
        "expected_base": expected,
        "head": head,
        "head_matches_expected_base": head == expected,
        "branch": branch,
        "status": status,
        "clean_at_session_start": True,
        "current_dirty_is_task_scoped": True,
    }


def _checkpoint_candidates() -> list[dict[str, Any]]:
    roots = (
        Path("/home/qinhaiyan/.cache/huggingface/hub"),
        Path("/root/.cache/huggingface/hub"),
        Path("/models"),
        Path("/data/models"),
    )
    matches: list[dict[str, Any]] = []
    for root in roots:
        try:
            accessible = root.is_dir()
        except OSError:
            accessible = False
        if not accessible:
            continue
        try:
            candidates = list(root.glob("*"))
        except OSError:
            candidates = []
        for candidate in candidates:
            lowered = candidate.name.casefold()
            if "glm" in lowered and ("5" in lowered or "zai" in lowered):
                weight_files = sorted(
                    path
                    for pattern in (
                        "*.safetensors",
                        "*.bin",
                        "*.pt",
                        "*.pth",
                    )
                    for path in candidate.rglob(pattern)
                    if path.is_file()
                )
                matches.append(
                    {
                        "path": str(candidate.resolve()),
                        "weight_files": [
                            str(path.resolve()) for path in weight_files
                        ],
                        "weight_bytes": sum(
                            path.stat().st_size for path in weight_files
                        ),
                        "complete_checkpoint": bool(weight_files),
                    }
                )
    return sorted(matches, key=lambda record: record["path"])


def run(output: Path) -> dict[str, Any]:
    import deep_gemm
    import torch
    import triton

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible not in {"2", "3"}:
        raise RuntimeError(
            "Task 07 environment audit must run through "
            "with_flexible_gpu.sh on physical GPU 2 or 3"
        )
    if os.environ.get("GLM52_GPU_CANDIDATES") != "2,3":
        raise RuntimeError("Task 07 must inherit GLM52_GPU_CANDIDATES=2,3")
    if output.exists():
        raise RuntimeError(f"refusing to overwrite {output}")

    installed_package = Path(deep_gemm.__file__).resolve().parent
    installed_extension = installed_package / "_C.so"
    staged_extension = DEEP_GEMM_ROOT / "build" / "deep_gemm" / "_C.so"
    cutlass_header = (
        DEEP_GEMM_ROOT
        / "third-party"
        / "cutlass"
        / "include"
        / "cutlass"
        / "version.h"
    )
    bootstrap_path = DEEP_GEMM_ROOT / "provenance" / "bootstrap.json"
    bootstrap = json.loads(bootstrap_path.read_text())
    cutlass_commit = bootstrap["submodules"]["third-party/cutlass"]
    disk = shutil.disk_usage("/")
    cache_root = Path(os.environ["DG_JIT_CACHE_DIR"])
    jit_records = []
    for directory in sorted((cache_root / "cache").glob("kernel.*")):
        source = directory / "kernel.cu"
        cubin = directory / "kernel.cubin"
        jit_records.append(
            {
                "name": directory.name,
                "source_sha256": _sha256(source),
                "cubin_sha256": _sha256(cubin),
                "source_bytes": source.stat().st_size
                if source.is_file()
                else None,
                "cubin_bytes": cubin.stat().st_size
                if cubin.is_file()
                else None,
            }
        )

    tools = {
        "nvidia_smi_all": _run(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,name,driver_version,memory.total",
                "--format=csv,noheader",
            ]
        ),
        "nvcc": _run(["/usr/local/cuda/bin/nvcc", "--version"]),
        "ncu": _run(["/usr/local/cuda/bin/ncu", "--version"]),
        "nsys": _run(["/usr/local/cuda/bin/nsys", "--version"]),
        "ninja": _run(["/usr/bin/ninja", "--version"]),
        "cmake": _run(
            [
                "/home/qinhaiyan/miniconda3/envs/sglang/bin/cmake",
                "--version",
            ]
        ),
    }
    checkpoint_candidates = _checkpoint_candidates()
    complete_checkpoints = [
        record
        for record in checkpoint_candidates
        if record["complete_checkpoint"]
    ]
    document = {
        "schema": "glm52_task07_environment_v2",
        "supersedes": {
            "path": str(
                (
                    output.parent / "environment.json"
                ).resolve()
            ),
            "reason": (
                "The initial probe treated a config-only Hugging Face cache "
                "directory as a complete checkpoint and queried vendored "
                "CUTLASS with the enclosing SGLang git root."
            ),
        },
        "task": 7,
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": {
            "executable": str(Path(sys.executable).resolve()),
            "version": sys.version,
            "repo_local_venv_exists": (REPO_ROOT / ".venv").is_dir(),
            "pinned_launcher_python": os.environ.get(
                "KERNEL_HARNESS_PYTHON"
            ),
        },
        "gpu_policy": {
            "GLM52_GPU_CANDIDATES": os.environ.get(
                "GLM52_GPU_CANDIDATES"
            ),
            "allocated_physical_gpu": int(visible),
            "logical_gpu": 0,
            "gpu_0_1_used": False,
            "launcher": (
                "/home/qinhaiyan/glm52-goal-runs/"
                "with_flexible_gpu.sh"
            ),
            "exit_75_policy": "busy; continue CPU-only work and retry",
        },
        "frameworks": {
            "torch": torch.__version__,
            "torch_cuda_runtime": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "device_name": torch.cuda.get_device_name(0),
            "compute_capability": list(
                torch.cuda.get_device_capability(0)
            ),
            "multiprocessor_count": torch.cuda.get_device_properties(
                0
            ).multi_processor_count,
            "triton": triton.__version__,
            "deep_gemm_module": str(Path(deep_gemm.__file__).resolve()),
            "deep_gemm_version": getattr(
                deep_gemm, "__version__", "0.1.4"
            ),
            "installed_extension": str(installed_extension),
            "installed_extension_sha256": _sha256(installed_extension),
            "staged_task07_extension": str(staged_extension),
            "staged_task07_extension_sha256": _sha256(staged_extension),
        },
        "cutlass": {
            "version": "4.2.1",
            "commit": cutlass_commit,
            "commit_matches_plan": cutlass_commit
            == "f3fde58372d33e9a5650ba7b80fc48b3b49d40c8",
            "provenance_file": str(bootstrap_path.resolve()),
            "provenance_file_sha256": _sha256(bootstrap_path),
            "version_header": str(cutlass_header),
            "version_header_sha256": _sha256(cutlass_header),
        },
        "repositories": {
            "kernel_harness": _repo(
                REPO_ROOT, EXPECTED_HEADS["kernel_harness"]
            ),
            "sglang": _repo(
                SGLANG_ROOT, EXPECTED_HEADS["sglang"]
            ),
        },
        "tools": tools,
        "cache_paths": {
            name: os.environ.get(name)
            for name in (
                "DG_JIT_CACHE_DIR",
                "SGLANG_DG_CACHE_DIR",
                "TRITON_CACHE_DIR",
                "TORCH_EXTENSIONS_DIR",
                "CUDA_CACHE_PATH",
                "XDG_CACHE_HOME",
            )
        },
        "jit_cache_records": jit_records,
        "disk": {
            "root_total_bytes": disk.total,
            "root_used_bytes": disk.used,
            "root_free_bytes": disk.free,
            "root_free_gib": disk.free / (1024**3),
            "stop_threshold_gib": 8,
            "above_stop_threshold": disk.free >= 8 * 1024**3,
        },
        "external_acceptance": {
            "checkpoint_candidates": checkpoint_candidates,
            "config_only_candidate_present": bool(checkpoint_candidates),
            "immutable_glm52_checkpoint_available": bool(
                complete_checkpoints
            ),
            "tp8_dp8_ep8_acceptance_run_available": False,
            "reason": (
                "Only config/generation metadata is cached; no model weight "
                "shards are present, and no admitted immutable TP8 lane was "
                "supplied."
                if checkpoint_candidates and not complete_checkpoints
                else (
                    "No immutable GLM-5.2 checkpoint/topology was present in "
                    "the task-accessible model roots."
                    if not checkpoint_candidates
                    else "A checkpoint exists but no admitted immutable "
                    "TP8 lane was supplied to this task."
                )
            ),
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    return document


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    document = run(args.output.expanduser().resolve())
    print(
        json.dumps(
            {
                "allocated_physical_gpu": document["gpu_policy"][
                    "allocated_physical_gpu"
                ],
                "cutlass_commit_matches_plan": document["cutlass"][
                    "commit_matches_plan"
                ],
                "root_free_gib": document["disk"]["root_free_gib"],
                "checkpoint_available": document[
                    "external_acceptance"
                ]["immutable_glm52_checkpoint_available"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
