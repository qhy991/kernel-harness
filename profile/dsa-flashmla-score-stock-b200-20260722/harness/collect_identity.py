#!/usr/bin/env python3
"""Persist exact repository, package, GPU, clock, and topology identity."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import subprocess
from pathlib import Path


KH_ROOT = Path(__file__).resolve().parents[3]
EXPECTED_SGLANG_ROOT = Path(
    "/home/qinhaiyan/glm52-goal-runs/04-dsa_decode_score_path/sglang"
).resolve()


def command(*argv: str, cwd: Path | None = None) -> str:
    return subprocess.run(
        argv,
        cwd=cwd,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    ).stdout.strip()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise RuntimeError(f"refusing to overwrite identity: {output}")

    sglang_root = Path(os.environ.get("SGLANG_ROOT", "")).resolve()
    if sglang_root != EXPECTED_SGLANG_ROOT:
        raise RuntimeError(
            f"SGLANG_ROOT must be {EXPECTED_SGLANG_ROOT}, got {sglang_root}"
        )
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if visible not in {"0", "1", "2", "3"}:
        raise RuntimeError(
            "campaign requires exactly one scheduler-selected physical GPU; "
            f"CUDA_VISIBLE_DEVICES={visible!r}"
        )

    import sgl_kernel
    import sgl_kernel.flash_mla as flash_mla
    import torch

    extension = Path(sgl_kernel.flashmla_ops.__file__).resolve()
    props = torch.cuda.get_device_properties(0)
    physical = visible
    gpu_query = command(
        "nvidia-smi",
        "-i",
        physical,
        "--query-gpu=index,uuid,name,pci.bus_id,driver_version,pstate,"
        "clocks.current.graphics,clocks.current.memory,clocks.max.graphics,"
        "clocks.max.memory,power.limit",
        "--format=csv,noheader,nounits",
    )
    result = {
        "physical_gpu": int(physical),
        "cuda_visible_devices": visible,
        "nvidia_smi_query": gpu_query,
        "nvidia_smi_clocks": command("nvidia-smi", "-i", physical, "-q", "-d", "CLOCK"),
        "nvidia_smi_topology": command("nvidia-smi", "topo", "-m"),
        "logical_device": {
            "name": torch.cuda.get_device_name(0),
            "major": props.major,
            "minor": props.minor,
            "multi_processor_count": props.multi_processor_count,
            "total_memory": props.total_memory,
        },
        "stack": {
            "python": command(str(Path(os.sys.executable).resolve()), "--version"),
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "sglang_kernel_distribution": importlib.metadata.version("sglang-kernel"),
            "sgl_kernel_module": str(Path(sgl_kernel.__file__).resolve()),
            "flash_mla_wrapper": str(Path(flash_mla.__file__).resolve()),
            "flashmla_extension": str(extension),
            "flashmla_extension_sha256": sha256(extension),
            "nvcc": command("nvcc", "--version"),
            "ncu": command("ncu", "--version"),
            "nsys": command("nsys", "--version"),
        },
        "repositories": {
            "kernel_harness": {
                "root": str(KH_ROOT),
                "head": command("git", "rev-parse", "HEAD", cwd=KH_ROOT),
                "status": command("git", "status", "--short", cwd=KH_ROOT),
            },
            "sglang": {
                "root": str(sglang_root),
                "head": command("git", "rev-parse", "HEAD", cwd=sglang_root),
                "status": command("git", "status", "--short", cwd=sglang_root),
            },
        },
        "environment": {
            key: os.environ.get(key)
            for key in (
                "CUDA_VISIBLE_DEVICES",
                "SGLANG_ROOT",
                "SGLANG_GLM52_OPT",
                "PYTHONPATH",
            )
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

