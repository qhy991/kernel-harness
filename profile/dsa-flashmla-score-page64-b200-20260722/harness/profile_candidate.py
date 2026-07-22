#!/usr/bin/env python3
"""Profile the isolated page64 candidate after setup and warmup."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path

from serving_native.runner import Runtime, TaskResult
from serving_native.workloads import get_workload


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SGLANG_ROOT = Path(
    "/home/qinhaiyan/glm52-goal-runs/04-dsa_decode_score_path/sglang"
).resolve()


def load_candidate(path: Path):
    spec = importlib.util.spec_from_file_location("goal04_page64_candidate", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if Path(os.environ.get("SGLANG_ROOT", "")).resolve() != EXPECTED_SGLANG_ROOT:
        raise RuntimeError(f"SGLANG_ROOT must be {EXPECTED_SGLANG_ROOT}")
    output = args.output.resolve()
    if output.exists():
        raise RuntimeError(f"refusing to overwrite {output}")

    candidate = load_candidate(args.candidate.resolve())
    runtime = Runtime(get_workload(args.task))
    torch = runtime.torch
    try:
        inputs = runtime.build_inputs()
        for _ in range(args.warmup):
            candidate.run(inputs, runtime)
        torch.cuda.synchronize(runtime.device)
        torch.cuda.profiler.start()
        torch.cuda.nvtx.range_push(f"goal04:page64:{args.task}:fused_region")
        result = None
        for _ in range(args.iterations):
            result = candidate.run(inputs, runtime)
        torch.cuda.synchronize(runtime.device)
        torch.cuda.nvtx.range_pop()
        torch.cuda.profiler.stop()
        if isinstance(result, TaskResult):
            result = result.observed
        assert result is not None
        evidence = runtime.runtime_evidence(inputs)
        assert evidence is not None
        # runtime_evidence describes the production reference path. Preserve
        # that mapping explicitly and identify the custom op that this driver
        # actually profiled, so an isolated namespace cannot be mislabeled as
        # the stock torch op in future traces.
        evidence["production_reference_python_symbol"] = evidence.pop("python_symbol")
        evidence["production_reference_torch_op"] = evidence.pop("torch_op")
        candidate_metadata = candidate.candidate_evidence()
        evidence.update(
            {
                "task": args.task,
                "implementation": "isolated page64 candidate",
                "candidate": str(args.candidate.resolve()),
                "warmup": args.warmup,
                "profiled_iterations": args.iterations,
                "output_shape": list(result.shape),
                "output_dtype": str(result.dtype),
                "output_checksum": float(result.float().sum().item()),
                "candidate_torch_op": (
                    f"{candidate_metadata['operator_namespace']}::fwd_kvcache_mla"
                ),
                "candidate_evidence": candidate_metadata,
            }
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
        print(json.dumps(evidence, indent=2, sort_keys=True))
        return 0
    finally:
        runtime.close()


if __name__ == "__main__":
    raise SystemExit(main())
