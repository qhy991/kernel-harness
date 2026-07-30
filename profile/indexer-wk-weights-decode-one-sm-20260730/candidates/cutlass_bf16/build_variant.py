#!/usr/bin/env python3
"""Build one immutable Task-11 CUTLASS 4.2.1 BF16 one-SM variant."""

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
VARIANTS = {
    "m16_128x16": dict(bucket_m=16, tile_m=128, tile_n=16),
    "m32_128x32": dict(bucket_m=32, tile_m=128, tile_n=32),
    # The plan permits one justified physical-N32 variant only after the exact
    # N16 route is measured. Keeping it enumerated does not build it.
    "m16_128x32": dict(bucket_m=16, tile_m=128, tile_n=32),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_output(root: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(root), *args], text=True
    ).strip()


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
    for name, value in zip(("MAJOR", "MINOR", "PATCH"), CUTLASS_VERSION):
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
    args = parser.parse_args()

    here = Path(__file__).resolve().parent
    sglang_root = args.sglang_root.expanduser().resolve(strict=True)
    cutlass_root = verify_cutlass_source(sglang_root)
    build_dir = args.build_root.expanduser().resolve() / args.variant
    build_dir.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    spec = VARIANTS[args.variant]
    module_name = f"task11_cutlass_{args.variant}"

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
            str(cutlass_root / "tools" / "util" / "include"),
        ],
        extra_cflags=["-O3", "-std=c++17"],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++17",
            "-lineinfo",
            "--ptxas-options=-v",
            f"-DTASK11_BUCKET_M={spec['bucket_m']}",
            f"-DTASK11_TILE_M={spec['tile_m']}",
            f"-DTASK11_TILE_N={spec['tile_n']}",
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
    manifest = {
        "schema": "glm52-task11-cutlass-build-v1",
        "variant": args.variant,
        "module_name": module_name,
        "shared_object": str(shared_object),
        "shared_object_sha256": sha256(shared_object),
        "cuda_arch_list": cuda_arch_list,
        "sglang_root": str(sglang_root),
        "sglang_revision": SGLANG_REVISION,
        "cutlass_root": str(cutlass_root),
        "cutlass_vendor_tree": CUTLASS_TREE,
        "cutlass_version": list(CUTLASS_VERSION),
        "sources": {str(path): sha256(path) for path in source_paths},
        "topology_intent": {
            "mma_cta_group": 1,
            "cluster": [1, 1, 1],
            "logical_problem": [160, spec["bucket_m"], 6144],
            "direct_output_layout": (
                "column-major D aliases caller BF16 [M,160]"
            ),
            "helper_launches": 0,
        },
        **spec,
    }
    args.manifest.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
