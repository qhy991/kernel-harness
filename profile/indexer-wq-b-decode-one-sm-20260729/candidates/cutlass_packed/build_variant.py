#!/usr/bin/env python3
"""Build one immutable Task-10 CUTLASS packed-scale one-SM variant."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

from torch.utils.cpp_extension import load


CUTLASS_REVISION = "f3fde58372d33e9a5650ba7b80fc48b3b49d40c8"
VARIANTS = {
    "m16_128x16": dict(bucket_m=16, tile_m=128, tile_n=16),
    "m16_256x16": dict(bucket_m=16, tile_m=256, tile_n=16),
    "m32_128x32": dict(bucket_m=32, tile_m=128, tile_n=32),
    "m32_256x32": dict(bucket_m=32, tile_m=256, tile_n=32),
    # Allowed only after the prescribed physical-N16 build is proven
    # infeasible.  The logical problem remains N'=16 and epilogue predicates
    # the unused half of the physical N32 UMMA tile.
    "m16_128x32_predicated": dict(bucket_m=16, tile_m=128, tile_n=32),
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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=sorted(VARIANTS), required=True)
    parser.add_argument("--cutlass-root", type=Path, required=True)
    parser.add_argument("--build-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()

    here = Path(__file__).resolve().parent
    cutlass_root = args.cutlass_root.expanduser().resolve(strict=True)
    build_dir = args.build_root.expanduser().resolve() / args.variant
    build_dir.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    spec = VARIANTS[args.variant]
    module_name = f"task10_cutlass_{args.variant}"

    revision = git_output(cutlass_root, "rev-parse", "HEAD")
    if revision != CUTLASS_REVISION:
        raise RuntimeError(
            f"CUTLASS revision mismatch: expected {CUTLASS_REVISION}, "
            f"got {revision}"
        )
    dirty = git_output(cutlass_root, "status", "--short")
    expected_dirty = (
        "M include/cutlass/gemm/collective/"
        "sm100_mma_warpspecialized_blockwise_scaling.hpp"
    )
    if dirty != expected_dirty:
        raise RuntimeError(
            "isolated CUTLASS tree has unexpected changes: "
            f"expected {expected_dirty!r}, got {dirty!r}"
        )

    cuda_arch_list = "10.0a+PTX"
    os.environ["TORCH_CUDA_ARCH_LIST"] = cuda_arch_list
    module = load(
        name=module_name,
        sources=[
            str(here / "binding.cpp"),
            str(here / "cutlass_packed_gemm.cu"),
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
            f"-DTASK10_BUCKET_M={spec['bucket_m']}",
            f"-DTASK10_TILE_M={spec['tile_m']}",
            f"-DTASK10_TILE_N={spec['tile_n']}",
        ],
        build_directory=str(build_dir),
        verbose=True,
    )
    shared_object = Path(module.__file__).resolve()
    patched_header = (
        cutlass_root
        / "include"
        / "cutlass"
        / "gemm"
        / "collective"
        / "sm100_mma_warpspecialized_blockwise_scaling.hpp"
    )
    manifest = {
        "schema": "glm52-task10-cutlass-build-v1",
        "variant": args.variant,
        "module_name": module_name,
        "shared_object": str(shared_object),
        "shared_object_sha256": sha256(shared_object),
        "cuda_arch_list": cuda_arch_list,
        "cutlass_root": str(cutlass_root),
        "cutlass_revision": revision,
        "cutlass_head_tree": git_output(
            cutlass_root, "rev-parse", "HEAD^{tree}"
        ),
        "cutlass_patched_header_sha256": sha256(patched_header),
        "sources": {
            str(path): sha256(path)
            for path in (
                here / "build_variant.py",
                here / "binding.cpp",
                here / "cutlass_packed_gemm.cu",
                here / "packed_ue8m0_cutlass_4_2_1.patch",
                patched_header,
            )
        },
        "topology_intent": {
            "mma_cta_group": 1,
            "cluster": [1, 1, 1],
            "logical_problem": [4096, spec["bucket_m"], 2048],
            "direct_output_layout": "column-major D aliases caller BF16 [M,4096]",
            "scale_adapter_launches": 0,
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
