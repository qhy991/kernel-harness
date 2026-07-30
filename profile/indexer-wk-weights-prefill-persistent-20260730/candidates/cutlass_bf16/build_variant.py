#!/usr/bin/env python3
"""Build one immutable Task-13 CUTLASS 4.2.1 BF16 variant."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

from torch.utils.cpp_extension import load

SGLANG_REVISION = "c7565dba14221c900df749af18a74052aee91158"
CUTLASS_TREE = "5b393769cfb402384cb360823af13dd615ba1048"
CUTLASS_VERSION = (4, 2, 1)
TASK11_TERMINAL_COMMIT = "b14aac5a88d7204819dcb0f85f50757c81e20e54"
TASK11_TERMINAL_DISPOSITION = "no-replacement"

# Task 11's weight-first 128x32 collective failed exact BF16 equality and was
# directionally slower than the stock projection kernels.  The Task-13 plan
# forbids independently repeating failed dependency routes, so B1 is retained
# only in TASK11_DEPENDENCY_REVIEW.json.  This builder exposes the distinct
# mandatory activation-first persistent/CLC route and one measured-evidence
# refinement of that route.
VARIANTS = {
    "persistent_clc_128x32": {
        "weight_first": 0,
        "tile_m": 128,
        "tile_n": 32,
        "route": "activation-first skinny-N dynamic persistent CLC",
    },
    "persistent_clc_refine_128x64": {
        "weight_first": 0,
        "tile_m": 128,
        "tile_n": 64,
        "route": "single-wave activation-first persistent CLC refinement",
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_output(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def verify_cutlass_source(sglang_root: Path) -> Path:
    revision = git_output(sglang_root, "rev-parse", "HEAD")
    if revision != SGLANG_REVISION:
        raise RuntimeError(
            f"SGLang revision mismatch: expected {SGLANG_REVISION}, got {revision}"
        )
    relative = Path("third_party/DeepGEMM-GLM52/third-party/cutlass")
    tree_line = git_output(sglang_root, "ls-tree", "HEAD", str(relative))
    fields = tree_line.split()
    if len(fields) < 3 or fields[1] != "tree" or fields[2] != CUTLASS_TREE:
        raise RuntimeError(
            f"vendored CUTLASS tree mismatch: expected {CUTLASS_TREE}, got {tree_line!r}"
        )
    if subprocess.run(
        ["git", "-C", str(sglang_root), "diff", "--quiet", "--", str(relative)],
        check=False,
    ).returncode:
        raise RuntimeError("vendored CUTLASS source has local modifications")
    root = (sglang_root / relative).resolve(strict=True)
    version_header = (root / "include/cutlass/version.h").read_text()
    for name, value in zip(("MAJOR", "MINOR", "PATCH"), CUTLASS_VERSION, strict=True):
        marker = f"#define CUTLASS_{name} {value}"
        if marker not in version_header:
            raise RuntimeError(f"vendored CUTLASS lacks {marker!r}")
    return root


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=sorted(VARIANTS), required=True)
    parser.add_argument("--sglang-root", type=Path, required=True)
    parser.add_argument("--build-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--task11-terminal-commit",
        required=True,
        help="reviewed terminal Task-11 Kernel-Harness commit",
    )
    args = parser.parse_args()

    if args.task11_terminal_commit != TASK11_TERMINAL_COMMIT:
        raise ValueError(
            "Task-11 dependency mismatch: expected reviewed terminal commit "
            f"{TASK11_TERMINAL_COMMIT}, got {args.task11_terminal_commit}"
        )

    here = Path(__file__).resolve().parent
    sglang_root = args.sglang_root.expanduser().resolve(strict=True)
    cutlass_root = verify_cutlass_source(sglang_root)
    build_dir = args.build_root.expanduser().resolve() / args.variant
    build_dir.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    spec = VARIANTS[args.variant]
    module_name = f"task13_cutlass_{args.variant}"

    cuda_arch_list = "10.0a+PTX"
    os.environ["TORCH_CUDA_ARCH_LIST"] = cuda_arch_list
    module = load(
        name=module_name,
        sources=[
            str(here / "binding.cpp"),
            str(here / "cutlass_bf16_gemm.cu"),
        ],
        extra_include_paths=[
            str(cutlass_root / "include"),
            str(cutlass_root / "tools/util/include"),
        ],
        extra_cflags=["-O3", "-std=c++17"],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++17",
            "-lineinfo",
            "--ptxas-options=-v",
            f"-DTASK13_WEIGHT_FIRST={spec['weight_first']}",
            f"-DTASK13_TILE_M={spec['tile_m']}",
            f"-DTASK13_TILE_N={spec['tile_n']}",
        ],
        build_directory=str(build_dir),
        verbose=True,
    )
    shared_object = Path(module.__file__).resolve()
    source_paths = (
        here / "build_variant.py",
        here / "binding.cpp",
        here / "cutlass_bf16_gemm.cu",
    )
    logical_m = 160 if spec["weight_first"] else 4096
    logical_n = 4096 if spec["weight_first"] else 160
    work_tiles = (
        (logical_m + spec["tile_m"] - 1) // spec["tile_m"]
    ) * ((logical_n + spec["tile_n"] - 1) // spec["tile_n"])
    manifest = {
        "schema": "glm52-task13-cutlass-build-v1",
        "variant": args.variant,
        "route": spec["route"],
        "module_name": module_name,
        "shared_object": str(shared_object),
        "shared_object_sha256": sha256(shared_object),
        "cuda_arch_list": cuda_arch_list,
        "sglang_root": str(sglang_root),
        "sglang_revision": SGLANG_REVISION,
        "cutlass_root": str(cutlass_root),
        "cutlass_vendor_tree": CUTLASS_TREE,
        "cutlass_version": list(CUTLASS_VERSION),
        "task11_dependency": {
            "terminal_commit": TASK11_TERMINAL_COMMIT,
            "terminal_disposition": TASK11_TERMINAL_DISPOSITION,
            "correct_collective_available": False,
            "failed_route_rebuilt": False,
            "review": str(
                here.parents[1] / "TASK11_DEPENDENCY_REVIEW.json"
            ),
        },
        "sources": {str(path): sha256(path) for path in source_paths},
        "weight_first": bool(spec["weight_first"]),
        "tile_m": spec["tile_m"],
        "tile_n": spec["tile_n"],
        "tile_k": 128,
        "logical_problem": [logical_m, logical_n, 6144],
        "logical_work_tiles": work_tiles,
        "topology_intent": {
            "mma_cta_group": 1,
            "cluster": [1, 1, 1],
            "scheduler": "PersistentTileSchedulerSm100/dynamic CLC",
            "caller_problem": [4096, 160, 6144],
            "caller_output": "contiguous BF16 [4096,160]",
            "timed_transforms": 0,
            "helper_launches": 0,
        },
    }
    args.manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
