#!/usr/bin/env python3
"""Apply the audited packed-UE8M0 patch to isolated CUTLASS 4.2.1."""

from __future__ import annotations

import argparse
import hashlib
import subprocess
from pathlib import Path


HEADER = Path(
    "include/cutlass/gemm/collective/"
    "sm100_mma_warpspecialized_blockwise_scaling.hpp"
)
ORIGINAL_SHA256 = (
    "ddb9540b67ab79df2f12e0490610332d2659841d8cf858986d4199e3a5fb67cd"
)
PATCHED_SHA256 = (
    "d582501ca3fd8000a85b5bb0d1f393dd2c6987b93963922a0024d06f30cc5931"
)
CUTLASS_REVISION = "f3fde58372d33e9a5650ba7b80fc48b3b49d40c8"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cutlass-root", type=Path, required=True)
    args = parser.parse_args()

    root = args.cutlass_root.expanduser().resolve(strict=True)
    revision = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != CUTLASS_REVISION:
        raise RuntimeError(
            f"pinned CUTLASS mismatch: expected {CUTLASS_REVISION}, "
            f"got {revision}"
        )
    header = root / HEADER
    before = sha256(header)
    if before == PATCHED_SHA256:
        print(f"already prepared: {header} {before}")
        return 0
    if before != ORIGINAL_SHA256:
        raise RuntimeError(
            f"pinned CUTLASS header mismatch: expected {ORIGINAL_SHA256}, "
            f"got {before}"
        )

    patch_path = Path(__file__).with_name(
        "packed_ue8m0_cutlass_4_2_1.patch"
    )
    subprocess.run(
        ["patch", "-l", "-p1", "--forward", "--batch"],
        cwd=root,
        input=patch_path.read_bytes(),
        check=True,
    )
    after = sha256(header)
    if after != PATCHED_SHA256:
        raise RuntimeError(
            f"patched CUTLASS header mismatch: expected {PATCHED_SHA256}, "
            f"got {after}"
        )
    print(f"prepared: {header} {after}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
