#!/usr/bin/env python3
"""Capture AB/BA stock/candidate production-region topology for Nsight Systems."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_candidate(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("task13_candidate_nsys", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import candidate {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sglang-root", type=Path, required=True)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[3]
    sglang_root = args.sglang_root.expanduser().resolve(strict=True)
    sys.path.insert(0, str(repo_root))
    sys.path.insert(0, str(sglang_root / "python"))

    import torch

    from serving_native.task13_region import Task13ProductionRegion

    candidate_path = args.candidate.expanduser().resolve(strict=True)
    module = load_candidate(candidate_path)
    region = Task13ProductionRegion(Task13ProductionRegion.REQUIRED_PARAMS)
    ranges = (
        ("task13-stock-ab", None, 0x31),
        ("task13-candidate-ab", module.matmul, 0xCE),
        ("task13-candidate-ba", module.matmul, 0x52),
        ("task13-stock-ba", None, 0xAD),
    )
    try:
        for _ in range(3):
            region.prepare_outputs(0xA5)
            region.run(region.inputs, enable_dual_stream=True)
            region.prepare_outputs(0x5A)
            region.run(
                region.inputs,
                wk_backend=module.matmul,
                enable_dual_stream=True,
            )
        torch.cuda.synchronize(region.device)

        input_hashes_before = region.input_hashes()
        hits_before = module.extension_hits()
        torch.cuda.cudart().cudaProfilerStart()
        for name, backend, poison in ranges:
            region.prepare_outputs(poison)
            torch.cuda.nvtx.range_push(name)
            region.run(
                region.inputs,
                wk_backend=backend,
                enable_dual_stream=True,
            )
            torch.cuda.synchronize(region.device)
            torch.cuda.nvtx.range_pop()
        torch.cuda.cudart().cudaProfilerStop()
        input_hashes_after = region.input_hashes()
        document = {
            "schema": "glm52-task13-nsys-capture-v1",
            "candidate": {
                "path": str(candidate_path),
                "sha256": sha256(candidate_path),
                "identity": module.CANDIDATE_IDENTITY,
                "manifest": os.environ["TASK13_CUTLASS_MANIFEST"],
            },
            "ranges": [
                {
                    "name": name,
                    "implementation": (
                        "stock" if backend is None else "candidate"
                    ),
                    "cache_poison": poison,
                }
                for name, backend, poison in ranges
            ],
            "extension_hits_delta": module.extension_hits() - hits_before,
            "inputs_immutable": input_hashes_before == input_hashes_after,
            "input_hashes_before": input_hashes_before,
            "input_hashes_after": input_hashes_after,
            "production_manifest": region.manifest(),
            "passed": (
                module.extension_hits() - hits_before == 2
                and input_hashes_before == input_hashes_after
            ),
        }
    finally:
        region.close()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    print(json.dumps(document, indent=2, sort_keys=True))
    return 0 if document["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
