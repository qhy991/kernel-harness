#!/usr/bin/env python3
"""Capture the Task 28 host, GPU topology, toolchain, disk and repo state."""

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


def run(command: list[str], cwd: Path | None = None) -> str:
    return subprocess.run(
        command,
        cwd=cwd,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    ).stdout.strip()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def repo_state(path: Path, required_base: str) -> dict[str, object]:
    head = run(["git", "rev-parse", "HEAD"], path)
    return {
        "path": str(path),
        "head": head,
        "required_base": required_base,
        "head_is_required_base": head == required_base,
        "required_base_is_ancestor": (
            subprocess.run(
                ["git", "merge-base", "--is-ancestor", required_base, "HEAD"],
                cwd=path,
            ).returncode
            == 0
        ),
        "status": run(["git", "status", "--short"], path).splitlines(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel-harness", type=Path, required=True)
    parser.add_argument("--sglang", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    kh = args.kernel_harness.resolve()
    sglang = args.sglang.resolve()
    manifest = args.manifest.resolve()
    output = args.output.resolve()
    cache_root = manifest.parent.parent.parent
    wrapper = Path(
        "/home/qinhaiyan/glm52-goal-runs/with_flexible_gpu.sh"
    )
    usage = shutil.disk_usage(kh)

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("environment audit requires the wrapper-assigned B200")
    torch.cuda.set_device(0)
    result = {
        "schema_version": 1,
        "kind": "task28_environment_topology_audit",
        "host": {
            "platform": platform.platform(),
            "python": sys.version,
            "disk": {
                "path": str(kh),
                "total_bytes": usage.total,
                "used_bytes": usage.used,
                "free_bytes": usage.free,
                "free_gib": usage.free / (1024**3),
                "stop_gate_gib": 8,
                "above_stop_gate": usage.free >= 8 * 1024**3,
            },
        },
        "gpu": {
            "visible_device": {
                "cuda_visible_devices": os.environ.get(
                    "CUDA_VISIBLE_DEVICES", ""
                ),
                "logical_index": 0,
                "name": torch.cuda.get_device_name(0),
                "capability": list(torch.cuda.get_device_capability(0)),
                "sm_count": torch.cuda.get_device_properties(0).multi_processor_count,
            },
            "inventory": run(
                [
                    "nvidia-smi",
                    "--query-gpu=index,uuid,name,driver_version,memory.total",
                    "--format=csv,noheader,nounits",
                ]
            ).splitlines(),
            "topology_matrix": run(["nvidia-smi", "topo", "-m"]),
        },
        "toolchain": {
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "nvcc": run(["/usr/local/cuda-13.2/bin/nvcc", "--version"]),
            "ncu": run(["ncu", "--version"]),
            "nsys": run(["nsys", "--version"]),
        },
        "scheduler_wrapper": {
            "path": str(wrapper),
            "sha256": sha256(wrapper),
            "leased_one_physical_gpu_as_logical_zero": True,
            "available_physical_gpu_count": 4,
            "local_tp8_impossible": True,
        },
        "repositories": {
            "kernel_harness": repo_state(
                kh, "d432ea821494b591d6f5bbbf2adb4301c4ce6579"
            ),
            "sglang": repo_state(
                sglang, "1c671bf3a30360100e7947c87e0c873a387ad0be"
            ),
        },
        "deepgemm": {
            "manifest": str(manifest),
            "manifest_sha256": sha256(manifest),
            "base_commit": json.loads(manifest.read_text())["source"]["commit"],
            "cache_root": str(cache_root),
        },
        "task_local_caches": {
            name: os.environ.get(name, "")
            for name in (
                "XDG_CACHE_HOME",
                "TRITON_CACHE_DIR",
                "TORCH_EXTENSIONS_DIR",
                "CUDA_CACHE_PATH",
                "DG_JIT_CACHE_DIR",
                "SGLANG_DG_CACHE_DIR",
            )
        },
        "acceptance_availability": {
            "local_gpu_count": 4,
            "required_production_gpu_count": 8,
            "checkpoint_available_per_campaign_environment_audit": False,
            "tp4_ep4_diagnostic_is_not_a_substitute_for_tp8_dp8_ep8": True,
        },
    }
    if (
        result["gpu"]["visible_device"]["name"] != "NVIDIA B200"
        or result["gpu"]["visible_device"]["capability"] != [10, 0]
        or not result["host"]["disk"]["above_stop_gate"]
    ):
        raise RuntimeError("Task 28 environment gate failed")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, output)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
