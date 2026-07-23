#!/usr/bin/env python3
"""Paired CUDA-graph oracle for the exact indexer wq_b packed GEMM."""

from __future__ import annotations

import argparse
import json
import os
import statistics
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


CANDIDATE = KERNEL_HARNESS_ROOT / "serving_native/candidates/indexer_wq_b_packed.py"
TASKS = {
    16: "linear_indexer_wq_b_decode_m16",
    32: "linear_indexer_wq_b_decode_m32",
}


def _as_result(value) -> TaskResult:
    return value if isinstance(value, TaskResult) else TaskResult(value)


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    index = (len(ordered) - 1) * q
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = index - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _capture_graphs(runtime: Runtime, inputs: dict, candidate):
    torch = runtime.torch

    runtime.prepare_inputs(inputs)
    reference_eager = runtime.reference(inputs)
    torch.cuda.synchronize(runtime.device)
    reference_snapshot = TaskResult(_clone_observed(reference_eager.observed))

    runtime.prepare_inputs(inputs)
    candidate_eager = _as_result(candidate.run(inputs, runtime))
    torch.cuda.synchronize(runtime.device)
    _compare(reference_snapshot, candidate_eager)

    reference_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(reference_graph):
        reference_graph_result = runtime.reference(inputs)

    candidate_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(candidate_graph):
        candidate_graph_result = _as_result(candidate.run(inputs, runtime))

    for _ in range(20):
        reference_graph.replay()
        candidate_graph.replay()
    torch.cuda.synchronize(runtime.device)

    reference_graph.replay()
    torch.cuda.synchronize(runtime.device)
    graph_reference_snapshot = TaskResult(
        _clone_observed(reference_graph_result.observed)
    )
    _compare(reference_snapshot, graph_reference_snapshot)

    candidate_graph.replay()
    torch.cuda.synchronize(runtime.device)
    graph_candidate_snapshot = TaskResult(
        _clone_observed(candidate_graph_result.observed)
    )
    _compare(reference_snapshot, graph_candidate_snapshot)
    return reference_graph, candidate_graph


def _measure_replay(runtime: Runtime, graph) -> float:
    start = runtime.torch.cuda.Event(enable_timing=True)
    end = runtime.torch.cuda.Event(enable_timing=True)
    start.record()
    graph.replay()
    end.record()
    end.synchronize()
    return float(start.elapsed_time(end))


def run_paired(m: int, repeat: int) -> dict:
    candidate = _load_candidate(CANDIDATE)
    assert candidate is not None
    runtime = Runtime(get_workload(TASKS[m]))
    try:
        inputs = runtime.build_inputs()
        reference_graph, candidate_graph = _capture_graphs(
            runtime, inputs, candidate
        )
        reference_ms: list[float] = []
        candidate_ms: list[float] = []
        paired_speedups: list[float] = []
        order: list[str] = []
        for index in range(repeat):
            if index % 2 == 0:
                ref = _measure_replay(runtime, reference_graph)
                cand = _measure_replay(runtime, candidate_graph)
                order.append("reference,candidate")
            else:
                cand = _measure_replay(runtime, candidate_graph)
                ref = _measure_replay(runtime, reference_graph)
                order.append("candidate,reference")
            reference_ms.append(ref)
            candidate_ms.append(cand)
            paired_speedups.append(ref / cand)

        return {
            "candidate": str(CANDIDATE),
            "correctness": "passed_eager_and_graph_replay",
            "execution_mode": "cuda_graph_replay",
            "m": m,
            "paired_order": order,
            "repeat": repeat,
            "reference_samples_ms": reference_ms,
            "candidate_samples_ms": candidate_ms,
            "paired_speedups": paired_speedups,
            "reference_median_ms": statistics.median(reference_ms),
            "candidate_median_ms": statistics.median(candidate_ms),
            "paired_p10_speedup": _percentile(paired_speedups, 0.10),
            "paired_p50_speedup": statistics.median(paired_speedups),
            "paired_p90_speedup": _percentile(paired_speedups, 0.90),
        }
    finally:
        runtime.close()


def profile_one(m: int, which: str) -> dict:
    candidate = _load_candidate(CANDIDATE)
    assert candidate is not None
    runtime = Runtime(get_workload(TASKS[m]))
    try:
        inputs = runtime.build_inputs()
        reference_graph, candidate_graph = _capture_graphs(
            runtime, inputs, candidate
        )
        graph = reference_graph if which == "reference" else candidate_graph
        runtime.torch.cuda.cudart().cudaProfilerStart()
        try:
            graph.replay()
            runtime.torch.cuda.synchronize(runtime.device)
        finally:
            runtime.torch.cuda.cudart().cudaProfilerStop()
        return {
            "candidate": str(CANDIDATE),
            "correctness": "passed_eager_and_graph_replay",
            "execution_mode": "cuda_graph_replay",
            "m": m,
            "profiled": which,
        }
    finally:
        runtime.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--m", type=int, choices=(16, 32))
    parser.add_argument("--repeat", type=int, default=100)
    parser.add_argument("--profile", choices=("reference", "candidate"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.profile is not None:
        if args.m is None:
            parser.error("--profile requires --m")
        payload: object = profile_one(args.m, args.profile)
    elif args.m is not None:
        payload = run_paired(args.m, args.repeat)
    else:
        payload = {
            "schema_version": 1,
            "results": [run_paired(m, args.repeat) for m in (16, 32)],
        }

    text = json.dumps(payload, indent=2, sort_keys=True)
    print(text, flush=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
