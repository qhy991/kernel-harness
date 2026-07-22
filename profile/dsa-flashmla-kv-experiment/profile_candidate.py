#!/usr/bin/env python3
"""Trace the isolated scheduler-bounded FlashMLA candidate."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import torch

from serving_native.runner import Runtime, TaskResult
from serving_native.workloads import get_workload


def tensor_abi(tensor):
    return {
        "device": str(tensor.device),
        "dtype": str(tensor.dtype),
        "shape": list(tensor.shape),
        "stride": list(tensor.stride()),
    }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_candidate(path: Path):
    spec = importlib.util.spec_from_file_location("goal01_profile_candidate", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("task")
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    candidate_path = args.candidate.resolve()
    candidate = load_candidate(candidate_path)
    library = candidate_path.parent / "artifacts" / "flashmla_goal01_ops.so"
    runtime = Runtime(get_workload(args.task))
    try:
        inputs = runtime.build_inputs()
        for _ in range(args.warmup):
            candidate.run(inputs, runtime)
        torch.cuda.synchronize(runtime.device)
        torch.cuda.profiler.start()
        with torch.cuda.nvtx.range(f"dsa_flashmla_kv_candidate/{args.task}"):
            output = None
            for _ in range(args.iterations):
                value = candidate.run(inputs, runtime)
                output = value.observed if isinstance(value, TaskResult) else value
        torch.cuda.profiler.stop()
        torch.cuda.synchronize(runtime.device)
        assert output is not None

        result = {
            "task": args.task,
            "candidate": str(candidate_path),
            "extension_path": str(library),
            "extension_sha256": sha256(library),
            "operator_namespace": "sgl_kernel_goal01",
            "execution_mode": "eager, current PyTorch CUDA stream",
            "iterations": args.iterations,
            "inputs": {
                key: tensor_abi(inputs[key])
                for key in (
                    "query",
                    "k_cache",
                    "block_table",
                    "cache_seqlens",
                    "tile_scheduler_metadata",
                    "num_splits",
                    "indices",
                )
            },
            "num_splits": [int(value) for value in inputs["num_splits"].cpu().tolist()],
            "output": tensor_abi(output),
            "environment": {
                "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "SGLANG_ROOT": os.environ.get("SGLANG_ROOT"),
            },
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        print(json.dumps(result, indent=2, sort_keys=True))
    finally:
        runtime.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
