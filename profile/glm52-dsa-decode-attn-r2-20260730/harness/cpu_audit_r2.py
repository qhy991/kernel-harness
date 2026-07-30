#!/usr/bin/env python3
"""CPU-only environment, source and provenance audit for round 2.

Records, with no CUDA initialization: the three worktrees' HEADs and dirty sets,
the pinned CUTLASS commit, toolchain versions, the task-local cache roots the
round is required to use, free space on the shared root volume, and the sha256
of every FlashMLA source file that feeds a build id.  Run before and after the
measurement leases so the report can state that the contract held throughout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

FLASHMLA = Path(
    "/home/qinhaiyan/glm52-hotspot-goal-runs/worktrees/dsa-decode-attn/flashmla"
)
SGLANG = Path(
    "/home/qinhaiyan/glm52-hotspot-goal-runs/worktrees/dsa-decode-attn/sglang"
)
HARNESS = Path(__file__).resolve().parents[3]

# Every file that feeds a provider build id, plus the round's new sources.
HASHED = (
    "csrc/glm52_hotspot/api_combine.cpp",
    "csrc/glm52_hotspot/combine.cuh",
    "csrc/glm52_hotspot/combine.h",
    "csrc/glm52_hotspot/v32_p1_consumer_scale.cu",
    "csrc/glm52_hotspot/v32_combine_c2_bucket_stages.cu",
    "csrc/glm52_hotspot/v32_r2a_prologue_overlap.cu",
    "csrc/sm100/decode/head64/config.h",
    "csrc/sm100/decode/head64/kernel.cuh",
    "csrc/sm100/decode/head64/kernel.h",
    "csrc/sm100/helpers.h",
    "csrc/kerutils/include/kerutils/device/sm100/intrinsics.cuh",
    "csrc/params.h",
)
CACHE_ENV = (
    "SGLANG_DG_CACHE_DIR",
    "DG_JIT_CACHE_DIR",
    "TRITON_CACHE_DIR",
    "TORCH_EXTENSIONS_DIR",
    "CUDA_CACHE_PATH",
    "XDG_CACHE_HOME",
    "GLM52_TASK_BUILD_DIR",
)
TASK_CACHE_ROOT = "/home/qinhaiyan/glm52-hotspot-goal-runs/cache/dsa_decode_attn_r2"


def run(cmd: list[str]) -> str:
    return subprocess.run(
        cmd, text=True, capture_output=True, check=False
    ).stdout.strip()


def run_lines(cmd: list[str]) -> list[str]:
    """Porcelain output must NOT be stripped: the two-column status prefix is
    significant, and stripping eats the leading space of the first record."""
    return subprocess.run(
        cmd, text=True, capture_output=True, check=False
    ).stdout.splitlines()


def repo(path: Path) -> dict[str, object]:
    dirty = run_lines(["git", "-C", str(path), "status", "--porcelain"])
    return {
        "path": str(path),
        "head": run(["git", "-C", str(path), "rev-parse", "HEAD"]),
        "branch": run(["git", "-C", str(path), "rev-parse", "--abbrev-ref", "HEAD"]),
        "tracked_dirty": sorted(
            line[3:].strip() for line in dirty if not line.startswith("??")
        ),
        "untracked": sorted(
            line[3:].strip() for line in dirty if line.startswith("??")
        ),
        "diff_check_clean": run(["git", "-C", str(path), "diff", "--check"]) == "",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--stage", default="pre")
    args = ap.parse_args()
    if os.environ.get("GLM52_PHYSICAL_GPU"):
        raise RuntimeError("the CPU audit must not hold a GPU lease")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    usage = shutil.disk_usage("/")
    caches = {k: os.environ.get(k) for k in CACHE_ENV}
    result = {
        "schema_version": 1,
        "stage": args.stage,
        "repos": {
            "flashmla": repo(FLASHMLA),
            "sglang": repo(SGLANG),
            "kernel_harness": repo(HARNESS),
        },
        "cutlass_commit": run(
            ["git", "-C", str(FLASHMLA / "csrc/cutlass"), "rev-parse", "HEAD"]
        ),
        "toolchain": {
            "nvcc": run(["nvcc", "--version"]).splitlines()[-1]
            if run(["nvcc", "--version"])
            else None,
            "ptxas": run(["ptxas", "--version"]).splitlines()[-1]
            if run(["ptxas", "--version"])
            else None,
        },
        "caches": caches,
        "all_caches_are_task_local": all(
            value is not None and value.startswith(TASK_CACHE_ROOT)
            for value in caches.values()
        ),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "disk_root": {
            "free_gib": round(usage.free / 2**30, 2),
            "used_pct": round(100.0 * usage.used / usage.total, 1),
            "above_8gib_floor": usage.free >= 8 * 2**30,
        },
        "source_sha256": {
            rel: hashlib.sha256((FLASHMLA / rel).read_bytes()).hexdigest()
            for rel in HASHED
            if (FLASHMLA / rel).is_file()
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "stage": args.stage,
                "flashmla_head": result["repos"]["flashmla"]["head"][:9],
                "flashmla_dirty": result["repos"]["flashmla"]["tracked_dirty"],
                "sglang_dirty": result["repos"]["sglang"]["tracked_dirty"],
                "cutlass": result["cutlass_commit"][:9],
                "all_caches_are_task_local": result["all_caches_are_task_local"],
                "disk_root": result["disk_root"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
