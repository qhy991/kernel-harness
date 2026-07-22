#!/usr/bin/env python3
"""Capture and replay stock/candidate FlashMLA calls at the exact goal shapes."""

from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
from pathlib import Path

import torch

from serving_native.runner import Runtime, TaskResult, _clone_observed, _compare
from serving_native.workloads import get_workload


def load_candidate(path: Path):
    spec = importlib.util.spec_from_file_location("goal01_graph_candidate", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def as_result(value) -> TaskResult:
    return value if isinstance(value, TaskResult) else TaskResult(value)


def capture(fn):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = fn()
    graph.replay()
    torch.cuda.synchronize()
    return graph, as_result(result)


def paired_graph_times(reference_graph, candidate_graph, repeat: int):
    def one(graph):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        return float(start.elapsed_time(end))

    reference = []
    candidate = []
    for index in range(repeat):
        if index % 2 == 0:
            reference.append(one(reference_graph))
            candidate.append(one(candidate_graph))
        else:
            candidate.append(one(candidate_graph))
            reference.append(one(reference_graph))
    ratios = [ref / cand for ref, cand in zip(reference, candidate)]
    ordered_ratios = sorted(ratios)
    ordered_reference = sorted(reference)
    ordered_candidate = sorted(candidate)
    return {
        "reference_median_ms": statistics.median(reference),
        "reference_p95_ms": ordered_reference[max(0, int(0.95 * repeat) - 1)],
        "candidate_median_ms": statistics.median(candidate),
        "candidate_p95_ms": ordered_candidate[max(0, int(0.95 * repeat) - 1)],
        "paired_median_speedup": statistics.median(ratios),
        "paired_p10_speedup": ordered_ratios[min(repeat - 1, int(0.1 * repeat))],
        "paired_p90_speedup": ordered_ratios[
            min(repeat - 1, max(0, int(0.9 * repeat) - 1))
        ],
        "repeat": repeat,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=50)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    candidate = load_candidate(args.candidate.resolve())
    runtime = Runtime(get_workload(args.task))
    try:
        inputs = runtime.build_inputs()
        reference_eager = runtime.reference(inputs)
        candidate_eager = as_result(candidate.run(inputs, runtime))
        torch.cuda.synchronize()
        _compare(TaskResult(_clone_observed(reference_eager.observed)), candidate_eager)

        reference_graph, reference_captured = capture(lambda: runtime.reference(inputs))
        candidate_graph, candidate_captured = capture(
            lambda: as_result(candidate.run(inputs, runtime))
        )
        reference_before_mutation = _clone_observed(reference_captured.observed)

        # Replay with changed input values to prove that neither graph returns a
        # stale capture-time output.
        inputs["query"].neg_()
        reference_graph.replay()
        candidate_graph.replay()
        torch.cuda.synchronize()
        reference_replay = TaskResult(_clone_observed(reference_captured.observed))
        candidate_replay = TaskResult(_clone_observed(candidate_captured.observed))
        _compare(reference_replay, candidate_replay)

        ref = reference_replay.observed.float()
        cand = candidate_replay.observed.float()
        mutation_change = float(
            (reference_before_mutation.float() - ref).abs().max().item()
        )
        if mutation_change == 0.0:
            raise AssertionError("CUDA graph replay returned stale capture-time output")
        result = {
            "task": args.task,
            "correctness": "pass",
            "max_abs_diff": float((ref - cand).abs().max().item()),
            "input_mutation_max_output_change": mutation_change,
            "output_shape": list(reference_replay.observed.shape),
            "output_dtype": str(reference_replay.observed.dtype),
            "timing": paired_graph_times(reference_graph, candidate_graph, args.repeat),
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        print(json.dumps(result, indent=2, sort_keys=True))
    finally:
        runtime.close()


if __name__ == "__main__":
    main()
