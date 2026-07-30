#!/usr/bin/env python3
"""Build one ``<main>__<combine>`` FlashMLA stack arm without holding a GPU.

The shared contract requires that builds do not reserve a GPU, so this script
refuses to run inside a lease.  nvcc/ptxas need no CUDA context; the provider
passes an explicit -gencode for sm_100f rather than querying the device.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
PROVIDER = (
    REPO_ROOT / "serving_native/candidates/flashmla_stack_decode_provider.py"
).resolve()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", required=True, help="<main>__<combine>")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    args = parse_args()
    if os.environ.get("GLM52_PHYSICAL_GPU"):
        raise RuntimeError("builds must not hold a GPU lease")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    main_variant, combine_variant = args.variant.split("__", 1)
    os.environ["GLM52_FLASHMLA_MAIN_VARIANT"] = main_variant
    os.environ["GLM52_FLASHMLA_COMBINE_VARIANT"] = combine_variant

    spec = importlib.util.spec_from_file_location(
        f"_glm52_build_{main_variant}_{combine_variant}", PROVIDER
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    extension = Path(module._EXTENSION.__file__).resolve()
    build_dir = extension.parent
    ninja = subprocess.run(
        ["ninja", "-v"], cwd=build_dir, text=True, capture_output=True, check=False
    )
    combined = ninja.stdout + ninja.stderr
    ptxas_lines = [
        line.strip()
        for line in combined.splitlines()
        if re.search(r"registers|spill|shared memory|stack frame", line)
    ]

    evidence = {
        "schema_version": 1,
        "variant": args.variant,
        "main_variant": main_variant,
        "combine_variant": combine_variant,
        "provider_info": module.PROVIDER_INFO,
        "extension": {
            "path": str(extension),
            "sha256": sha256(extension),
            "size_bytes": extension.stat().st_size,
        },
        "build_dir": str(build_dir),
        "ninja_rebuild_was_noop": "ninja: no work to do" in combined,
        "ptxas_resource_lines": ptxas_lines,
        "cuda_context_created": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "variant": args.variant,
                "role": module.PROVIDER_INFO["role"],
                "build_id": module.PROVIDER_INFO["build_id"][:16],
                "module_name": module.PROVIDER_INFO["module_name"],
                "so_sha256": evidence["extension"]["sha256"][:16],
                "ptxas": ptxas_lines[:6],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
