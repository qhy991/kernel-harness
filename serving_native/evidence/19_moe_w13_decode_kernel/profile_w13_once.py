#!/usr/bin/env python3
"""Launch one warmup and one NVTX-delimited production W13 call."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from serving_native.runner import Runtime, _load_candidate
from serving_native.workloads import get_workload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("workload")
    parser.add_argument("--candidate")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    workload = get_workload(args.workload)
    candidate = _load_candidate(args.candidate)
    runtime = Runtime(workload)
    try:
        inputs = runtime.build_inputs()

        # First launch materializes the stock JIT kernel and is the NCU
        # launch-skip target. The profiled launch is stock or candidate.
        runtime.reference(inputs)
        torch.cuda.synchronize(runtime.device)

        torch.cuda.nvtx.range_push("glm52_w13_profile")
        try:
            result = (
                runtime.reference(inputs)
                if candidate is None
                else candidate.run(inputs, runtime)
            )
        finally:
            torch.cuda.nvtx.range_pop()
        torch.cuda.synchronize(runtime.device)

        facts = {
            "workload": workload.name,
            "candidate": str(Path(args.candidate).resolve()) if args.candidate else None,
            "expected_m": inputs["expected_m"],
            "masked_m": inputs["masked_m"].tolist(),
            "recipe_a": inputs["recipe_a"],
            "recipe_b": inputs["recipe_b"],
            "stream": int(torch.cuda.current_stream(runtime.device).cuda_stream),
            "result_type": type(result).__name__,
        }
        output = Path(args.output).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(facts, indent=2, sort_keys=True) + "\n")
        return 0
    finally:
        runtime.close()


if __name__ == "__main__":
    raise SystemExit(main())
