#!/usr/bin/env python3
"""Correctness-check and profile one native packed-scale candidate launch."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


KERNEL_HARNESS_ROOT = Path(
    "/home/qinhaiyan/glm52-goal-runs/15-indexer_wq_b_decode/kernel-harness"
)
if str(KERNEL_HARNESS_ROOT) not in sys.path:
    sys.path.insert(0, str(KERNEL_HARNESS_ROOT))

os.environ["SGLANG_GLM52_OPT"] = "0"

from serving_native.runner import (
    Runtime,
    TaskResult,
    _clone_observed,
    _compare,
    _load_candidate,
)
from serving_native.workloads import get_workload


def _as_result(value) -> TaskResult:
    return value if isinstance(value, TaskResult) else TaskResult(value)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "task",
        choices=(
            "linear_indexer_wq_b_decode_m16",
            "linear_indexer_wq_b_decode_m32",
        ),
    )
    parser.add_argument("candidate")
    parser.add_argument(
        "--cuda-profiler-range",
        action="store_true",
        help="Bracket only the measured candidate launch with cudaProfilerStart/Stop.",
    )
    args = parser.parse_args()

    candidate = _load_candidate(args.candidate)
    assert candidate is not None
    workload = get_workload(args.task)
    runtime = Runtime(workload)
    try:
        inputs = runtime.build_inputs()
        runtime.prepare_inputs(inputs)
        reference = runtime.reference(inputs)
        runtime.torch.cuda.synchronize(runtime.device)
        reference_snapshot = TaskResult(_clone_observed(reference.observed))

        runtime.prepare_inputs(inputs)
        candidate_once = _as_result(candidate.run(inputs, runtime))
        runtime.torch.cuda.synchronize(runtime.device)
        _compare(reference_snapshot, candidate_once)

        print(
            json.dumps(
                {
                    "candidate": str(Path(args.candidate).resolve()),
                    "profile_range": "cudaProfilerApi"
                    if args.cuda_profiler_range
                    else "none",
                    "workload": workload.name,
                    "correctness": "passed",
                },
                indent=2,
                sort_keys=True,
            ),
            flush=True,
        )

        runtime.prepare_inputs(inputs)
        if args.cuda_profiler_range:
            runtime.torch.cuda.cudart().cudaProfilerStart()
        try:
            candidate.run(inputs, runtime)
            runtime.torch.cuda.synchronize(runtime.device)
        finally:
            if args.cuda_profiler_range:
                runtime.torch.cuda.cudart().cudaProfilerStop()
        return 0
    finally:
        runtime.close()


if __name__ == "__main__":
    raise SystemExit(main())
