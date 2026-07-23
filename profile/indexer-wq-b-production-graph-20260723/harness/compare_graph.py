#!/usr/bin/env python3
"""Paired CUDA-graph oracle for one serving-native reference/candidate pair."""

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

from serving_native.runner import (  # noqa: E402
    Runtime,
    TaskResult,
    _clone_observed,
    _compare,
    _load_candidate,
)
from serving_native.workloads import get_workload  # noqa: E402


def _as_result(value) -> TaskResult:
    return value if isinstance(value, TaskResult) else TaskResult(value)


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    index = (len(ordered) - 1) * q
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = index - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _snapshot(runtime: Runtime, result) -> TaskResult:
    runtime.torch.cuda.synchronize(runtime.device)
    return TaskResult(_clone_observed(_as_result(result).observed))


def _capture_graphs(runtime: Runtime, inputs: dict, candidate):
    torch = runtime.torch

    runtime.prepare_inputs(inputs, cache_poison=0xA5)
    reference_snapshot = _snapshot(runtime, runtime.reference(inputs))

    runtime.prepare_inputs(inputs, cache_poison=0x3C)
    candidate_snapshot = _snapshot(runtime, candidate.run(inputs, runtime))
    _compare(reference_snapshot, candidate_snapshot)

    runtime.prepare_inputs(inputs, cache_poison=0x5A)
    reference_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(reference_graph):
        reference_graph_result = runtime.reference(inputs)

    runtime.prepare_inputs(inputs, cache_poison=0xC3)
    candidate_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(candidate_graph):
        candidate_graph_result = _as_result(candidate.run(inputs, runtime))

    for _ in range(20):
        reference_graph.replay()
        candidate_graph.replay()
    torch.cuda.synchronize(runtime.device)

    runtime.prepare_inputs(inputs, cache_poison=0x69)
    reference_graph.replay()
    graph_reference_snapshot = _snapshot(runtime, reference_graph_result)
    _compare(reference_snapshot, graph_reference_snapshot)

    runtime.prepare_inputs(inputs, cache_poison=0x96)
    candidate_graph.replay()
    graph_candidate_snapshot = _snapshot(runtime, candidate_graph_result)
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


def run_paired(task: str, candidate_path: Path, repeat: int) -> dict:
    candidate = _load_candidate(str(candidate_path))
    assert candidate is not None
    runtime = Runtime(get_workload(task))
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
            "candidate": str(candidate_path),
            "correctness": "passed_eager_and_graph_replay_with_cache_poison",
            "execution_mode": "cuda_graph_replay",
            "paired_order": order,
            "repeat": repeat,
            "task": task,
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


def profile_one(task: str, candidate_path: Path, which: str) -> dict:
    candidate = _load_candidate(str(candidate_path))
    assert candidate is not None
    runtime = Runtime(get_workload(task))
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
            "candidate": str(candidate_path),
            "correctness": "passed_eager_and_graph_replay_with_cache_poison",
            "execution_mode": "cuda_graph_replay",
            "profiled": which,
            "task": task,
        }
    finally:
        runtime.close()


def profile_eager(task: str, candidate_path: Path, which: str) -> dict:
    candidate = _load_candidate(str(candidate_path))
    assert candidate is not None
    runtime = Runtime(get_workload(task))
    try:
        inputs = runtime.build_inputs()
        runtime.prepare_inputs(inputs, cache_poison=0xA5)
        reference_snapshot = _snapshot(runtime, runtime.reference(inputs))
        runtime.prepare_inputs(inputs, cache_poison=0x3C)
        candidate_snapshot = _snapshot(runtime, candidate.run(inputs, runtime))
        _compare(reference_snapshot, candidate_snapshot)
        runtime.prepare_inputs(
            inputs, cache_poison=0x5A if which == "reference" else 0xC3
        )
        runtime.torch.cuda.cudart().cudaProfilerStart()
        try:
            result = (
                runtime.reference(inputs)
                if which == "reference"
                else candidate.run(inputs, runtime)
            )
            _snapshot(runtime, result)
        finally:
            runtime.torch.cuda.cudart().cudaProfilerStop()
        return {
            "candidate": str(candidate_path),
            "correctness": "passed_eager_with_cache_poison",
            "execution_mode": "eager_dual_stream",
            "profiled": which,
            "task": task,
        }
    finally:
        runtime.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("task")
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--repeat", type=int, default=100)
    parser.add_argument("--profile", choices=("reference", "candidate"))
    parser.add_argument("--eager-profile", choices=("reference", "candidate"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.profile is not None and args.eager_profile is not None:
        parser.error("--profile and --eager-profile are mutually exclusive")

    candidate_path = args.candidate.expanduser().resolve()
    if args.profile is not None:
        payload = profile_one(args.task, candidate_path, args.profile)
    elif args.eager_profile is not None:
        payload = profile_eager(args.task, candidate_path, args.eager_profile)
    else:
        payload = run_paired(args.task, candidate_path, args.repeat)
    text = json.dumps(payload, indent=2, sort_keys=True)
    print(text, flush=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
