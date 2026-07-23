#!/usr/bin/env python3
"""CUDA-graph liveness/correctness check for fused-W13 local paths."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from serving_native.runner import (
    Runtime,
    TaskResult,
    _compare,
    _load_candidate,
    _snapshot_task_result,
)
from serving_native.workloads import get_workload


SUPPORTED = {"moe_grouped_masked", "moe_w13_handoff", "moe_compute_region"}


def _snapshot(result: TaskResult) -> TaskResult:
    return _snapshot_task_result(result)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task")
    parser.add_argument("--candidate")
    parser.add_argument("--replays", type=int, default=5)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.replays < 2:
        parser.error("--replays must be >= 2")

    workload = get_workload(args.task)
    if workload.family not in SUPPORTED:
        raise RuntimeError(f"unsupported graph workload family: {workload.family}")
    module = _load_candidate(args.candidate)
    runtime = Runtime(workload)
    torch = runtime.torch
    try:
        inputs = runtime.build_inputs()
        original_activation = inputs["activation_fp8"].clone()
        zero_activation = torch.zeros_like(original_activation)

        def call() -> TaskResult:
            if module is None:
                return runtime.reference(inputs)
            value = module.run(inputs, runtime)
            return value if isinstance(value, TaskResult) else TaskResult(value)

        # Compile and allocate outside capture on a side stream.
        warmup_stream = torch.cuda.Stream(device=runtime.device)
        warmup_stream.wait_stream(torch.cuda.current_stream(runtime.device))
        with torch.cuda.stream(warmup_stream):
            for _ in range(3):
                runtime.prepare_inputs(inputs)
                call()
        torch.cuda.current_stream(runtime.device).wait_stream(warmup_stream)
        torch.cuda.synchronize(runtime.device)

        runtime.prepare_inputs(inputs)
        warmup_stream.wait_stream(torch.cuda.current_stream(runtime.device))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=warmup_stream):
            captured_result = call()
        torch.cuda.synchronize(runtime.device)

        replay_records = []
        first_nonzero = None
        for replay in range(args.replays):
            source = original_activation if replay % 2 == 0 else zero_activation
            inputs["activation_fp8"].copy_(source)
            runtime.prepare_inputs(inputs)
            graph.replay()
            torch.cuda.synchronize(runtime.device)
            candidate_snapshot = _snapshot(captured_result)

            runtime.prepare_inputs(inputs)
            eager_reference = runtime.reference(inputs)
            torch.cuda.synchronize(runtime.device)
            eager_snapshot = _snapshot(eager_reference)
            _compare(eager_snapshot, candidate_snapshot)

            valid_counts = candidate_snapshot.state["valid_counts"]
            checksum = float(
                sum(
                    candidate_snapshot.observed[expert, :count]
                    .float()
                    .abs()
                    .sum()
                    .item()
                    for expert, count in enumerate(valid_counts)
                )
            )
            if replay % 2 == 0:
                if first_nonzero is None:
                    first_nonzero = checksum
                elif checksum != first_nonzero:
                    raise AssertionError(
                        "same-input graph replay produced a different checksum"
                    )
            elif checksum != 0.0:
                raise AssertionError("zero activation did not produce zero valid rows")
            replay_records.append(
                {
                    "replay": replay,
                    "input": "original" if replay % 2 == 0 else "zero",
                    "valid_abs_sum": checksum,
                    "correct": True,
                }
            )

        if first_nonzero is None or first_nonzero == 0.0:
            raise AssertionError("graph replay liveness probe had no nonzero output")
        result = {
            "schema_version": 1,
            "task": args.task,
            "family": workload.family,
            "candidate": (
                str(Path(args.candidate).expanduser().resolve())
                if args.candidate
                else None
            ),
            "graph_mode": "torch.cuda.CUDAGraph local component diagnostic",
            "production_decode_cuda_graph_runner": False,
            "replays": replay_records,
            "alternating_input_liveness_passed": True,
            "eager_stock_correctness_passed": True,
            "deep_gemm_pdl": runtime.deep_gemm_pdl,
        }
        output = Path(args.output).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    finally:
        runtime.close()


if __name__ == "__main__":
    raise SystemExit(main())
