#!/usr/bin/env python3
"""Build one immutable Task-05 CUTLASS packed-scale variant."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from torch.utils.cpp_extension import load


VARIANTS = {
    "direct_128x256": dict(tile_m=128, tile_n=256, transpose=0),
    "direct_256x128": dict(tile_m=256, tile_n=128, transpose=0),
    "transpose_256x128": dict(tile_m=256, tile_n=128, transpose=1),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=sorted(VARIANTS), required=True)
    parser.add_argument("--cutlass-root", type=Path, required=True)
    parser.add_argument("--build-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()

    here = Path(__file__).resolve().parent
    cutlass_root = args.cutlass_root.expanduser().resolve()
    build_dir = args.build_root.expanduser().resolve() / args.variant
    build_dir.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    spec = VARIANTS[args.variant]
    module_name = f"task05_cutlass_{args.variant}"

    # Keep the exact final PTX alongside sm_100a machine code so the immutable
    # shared object proves both tcgen05.mma.cta_group::2 and UTCQMMA.2CTA.
    cuda_arch_list = "10.0a+PTX"
    os.environ["TORCH_CUDA_ARCH_LIST"] = cuda_arch_list
    module = load(
        name=module_name,
        sources=[str(here / "binding.cpp"), str(here / "cutlass_packed_gemm.cu")],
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
            f"-DTASK05_TILE_M={spec['tile_m']}",
            f"-DTASK05_TILE_N={spec['tile_n']}",
            f"-DTASK05_TRANSPOSE_EQUIVALENT={spec['transpose']}",
        ],
        build_directory=str(build_dir),
        verbose=True,
    )
    shared_object = Path(module.__file__).resolve()
    manifest = {
        "schema": "glm52-task05-cutlass-build-v1",
        "variant": args.variant,
        "module_name": module_name,
        "shared_object": str(shared_object),
        "shared_object_sha256": sha256(shared_object),
        "cuda_arch_list": cuda_arch_list,
        "cutlass_root": str(cutlass_root),
        "cutlass_revision": "f3fde58372d33e9a5650ba7b80fc48b3b49d40c8",
        "cutlass_tree_sha256": "5b393769cfb402384cb360823af13dd615ba1048",
        "sources": {
            str(path): sha256(path)
            for path in (
                here / "build_variant.py",
                here / "binding.cpp",
                here / "cutlass_packed_gemm.cu",
                cutlass_root
                / "include"
                / "cutlass"
                / "gemm"
                / "collective"
                / "sm100_mma_warpspecialized_blockwise_scaling.hpp",
            )
        },
        **spec,
    }
    args.manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
