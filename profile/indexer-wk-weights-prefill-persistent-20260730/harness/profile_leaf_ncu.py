#!/usr/bin/env python3
"""Emit one warmed Task-13 stock or candidate leaf inside a named NVTX range."""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from typing import Any


def load_candidate(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("task13_candidate_ncu", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import candidate {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--implementation",
        choices=("stock", "candidate"),
        required=True,
    )
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--sglang-root", type=Path, required=True)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[3]
    sglang_root = args.sglang_root.expanduser().resolve(strict=True)
    sys.path.insert(0, str(repo_root))
    sys.path.insert(0, str(sglang_root / "python"))

    import torch

    from serving_native.task13_region import Task13ProductionRegion

    module = load_candidate(args.candidate.expanduser().resolve(strict=True))
    region = Task13ProductionRegion(Task13ProductionRegion.REQUIRED_PARAMS)
    backend = None if args.implementation == "stock" else module.matmul
    name = f"task13-{args.implementation}-leaf"
    try:
        for _ in range(5):
            region.run_leaf(backend)
        torch.cuda.synchronize(region.device)
        torch.cuda.nvtx.range_push(name)
        region.run_leaf(backend)
        torch.cuda.synchronize(region.device)
        torch.cuda.nvtx.range_pop()
    finally:
        region.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
