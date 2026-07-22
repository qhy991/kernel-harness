#!/usr/bin/env python3
"""Capture scheduler-bound provenance without serializing the ambient environment."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import torch


def command(*args: str, cwd: Path | None = None) -> str:
    result = subprocess.run(args, cwd=cwd, text=True, capture_output=True, check=False)
    return (result.stdout + result.stderr).strip()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def tree_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    for child in sorted(
        item
        for item in path.rglob("*")
        if item.is_file() and item.suffix != ".pyc" and "__pycache__" not in item.parts
    ):
        digest.update(str(child.relative_to(path)).encode())
        digest.update(child.read_bytes())
    return digest.hexdigest()


def version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--sglang", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--stage", choices=("before", "after"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    physical_gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not physical_gpu or "," in physical_gpu:
        raise RuntimeError("single-GPU metadata requires one scheduler-selected GPU")
    torch.cuda.set_device(0)
    props = torch.cuda.get_device_properties(0)
    flashinfer_spec = importlib.util.find_spec("flashinfer")
    sglang_spec = importlib.util.find_spec("sglang")
    result = {
        "schema_version": 1,
        "stage": args.stage,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "host": platform.node(),
        "platform": platform.platform(),
        "scheduler": {
            "wrapper": "/home/qinhaiyan/glm52-goal-runs/with_flexible_gpu.sh",
            "physical_gpu_from_wrapper": physical_gpu,
            "logical_gpu": 0,
        },
        "gpu": {
            "name": props.name,
            "uuid": str(getattr(props, "uuid", "unavailable")),
            "compute_capability": list(torch.cuda.get_device_capability(0)),
            "sm_count": props.multi_processor_count,
            "nvidia_smi": command(
                "nvidia-smi",
                "-i",
                physical_gpu,
                "--query-gpu=index,uuid,name,pci.bus_id,pstate,clocks.current.sm,clocks.current.memory,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ),
        },
        "stack": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "flashinfer_python": version("flashinfer-python"),
            "flashinfer_cubin": version("flashinfer-cubin"),
            "sglang": version("sglang"),
            "sgl_kernel": version("sglang-kernel"),
            "flashinfer_import": flashinfer_spec.origin if flashinfer_spec else None,
            "sglang_import": sglang_spec.origin if sglang_spec else None,
            "ncu": command("ncu", "--version"),
            "nsys": command("nsys", "--version"),
        },
        "repositories": {
            "kernel_harness": {
                "path": str(args.repo.resolve()),
                "head": command("git", "rev-parse", "HEAD", cwd=args.repo),
                "status": command("git", "status", "--short", cwd=args.repo),
            },
            "sglang": {
                "path": str(args.sglang.resolve()),
                "head": command("git", "rev-parse", "HEAD", cwd=args.sglang),
                "status": command("git", "status", "--short", cwd=args.sglang),
            },
        },
        "candidate": {
            "path": str(args.candidate.resolve()),
            "tree_sha256": tree_sha256(args.candidate),
            "candidate_py_sha256": sha256(args.candidate / "candidate.py"),
        },
        "selected_environment": {
            key: os.environ.get(key)
            for key in (
                "CUDA_VISIBLE_DEVICES",
                "SGLANG_ROOT",
                "FLASHINFER_LOGLEVEL",
                "FLASHINFER_JIT_LINEINFO",
                "TORCH_CUDA_ARCH_LIST",
            )
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
