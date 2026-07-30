"""CPU-only environment / source / ABI audit for the MoE W2 decode round-2 goal.

Runs before any GPU work and refuses to run if CUDA is visible, so it can never
perturb a lease or initialize a context.  Emits one JSON artifact recording the
toolchain, the three pinned source bases, the frozen candidate template
constants parsed out of the JIT'd kernel source, and free disk against the
plan's 8 GiB floor.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

DISK_FLOOR_GIB = 8.0

REPOS = {
    "kernel_harness": "/home/qinhaiyan/glm52-hotspot-goal-runs/worktrees/moe-down-decode/kernel-harness",
    "sglang": "/home/qinhaiyan/glm52-hotspot-goal-runs/worktrees/moe-down-decode/sglang",
    "deepgemm": "/home/qinhaiyan/glm52-hotspot-goal-runs/worktrees/moe-down-decode/deepgemm",
}

# The frozen decode ABI the candidate must have been compiled for.
EXPECTED_TEMPLATE = {
    "SHAPE_N": "6144",
    "SHAPE_K": "2048",
    "BLOCK_M": "16",
    "BLOCK_N": "128",
    "BLOCK_K": "128",
    "NUM_GROUPS": "32",
    "NUM_STAGES": "12",
    "NUM_SMS": "148",
    "NUM_MULTICAST": "2",
    "SWAP_AB": "1",
    "GEMM_TYPE": "GemmType::MGroupedMasked",
}


def _sh(*cmd: str) -> str:
    try:
        return subprocess.run(
            cmd, capture_output=True, text=True, timeout=60
        ).stdout.strip()
    except Exception as exc:  # pragma: no cover - diagnostics only
        return f"<error: {exc}>"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jit-cache", type=Path, default=Path(
        "/home/qinhaiyan/glm52-hotspot-goal-runs/cache/moe_w2_decode/deepgemm/cache"
    ))
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible not in ("", "-1", None):
        raise SystemExit(
            f"refusing to run with CUDA_VISIBLE_DEVICES={visible!r}: this audit "
            "is CPU-only and must not initialize a device"
        )

    audit: dict[str, object] = {
        "cpu_only": True,
        "cuda_visible_devices": visible,
        "toolchain": {
            "nvcc": _sh("/usr/local/cuda/bin/nvcc", "--version").splitlines()[-2:],
            "ncu": _sh("ncu", "--version").splitlines()[:1],
            "nsys": _sh("nsys", "--version").splitlines()[:1],
            "driver": _sh(
                "nvidia-smi", "--query-gpu=name,driver_version",
                "--format=csv,noheader",
            ).splitlines(),
        },
        "repositories": {},
        "disk": {},
    }

    for name, path in REPOS.items():
        entry = {
            "path": path,
            "head": _sh("git", "-C", path, "rev-parse", "HEAD"),
            "branch": _sh("git", "-C", path, "rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(_sh("git", "-C", path, "status", "--porcelain")),
        }
        if name == "deepgemm":
            entry["submodules"] = _sh(
                "git", "-C", path, "submodule", "status"
            ).splitlines()
        audit["repositories"][name] = entry

    # Frozen candidate template identity, parsed from the JIT'd kernel source.
    entries = sorted(args.jit_cache.glob("kernel.infini_kernel_glm52_moe_w2_decode*"))
    templates = []
    for entry in entries:
        src = entry / "kernel.cu"
        cubin = entry / "kernel.cubin"
        if not src.is_file():
            continue
        defines = dict(
            re.findall(
                r"#define DEEP_GEMM_GLM52_MOE_W2_DECODE_(\w+)\s+(.+)",
                src.read_text(),
            )
        )
        record = {
            "jit_key": entry.name.rsplit(".", 1)[-1],
            "symbol": defines.get("KERNEL_NAME"),
            "constants": {k: defines.get(k, "").strip() for k in EXPECTED_TEMPLATE},
            "matches_frozen_abi": all(
                defines.get(k, "").strip() == v
                for k, v in EXPECTED_TEMPLATE.items()
            ),
        }
        if cubin.is_file():
            record["cubin_sha256"] = hashlib.sha256(cubin.read_bytes()).hexdigest()
            # PDL: cudaGridDependencySynchronize() is a CUDA intrinsic, not the
            # macro-gated CUTLASS wrapper, so it is always emitted.  On SM100 it
            # lowers to ACQBULK in SASS; assert it survived into the binary.
            sass = _sh("/usr/local/cuda/bin/cuobjdump", "-sass", str(cubin))
            record["sass_acqbulk_count"] = sass.count("ACQBULK")
            record["griddepcontrol_present"] = sass.count("ACQBULK") > 0
        templates.append(record)
    audit["candidate_templates"] = templates

    usage = shutil.disk_usage("/")
    free_gib = usage.free / 2**30
    audit["disk"] = {
        "free_gib": round(free_gib, 2),
        "floor_gib": DISK_FLOOR_GIB,
        "above_floor": free_gib >= DISK_FLOOR_GIB,
    }

    text = json.dumps(audit, indent=2, sort_keys=True)
    args.output.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
