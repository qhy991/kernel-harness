#!/usr/bin/env python3
"""Paired CUDA-graph A/B for the exact GLM-5.2 FlashMLA-KV buckets."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import sys
from typing import Any, Callable

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from serving_native.runner import (
    Runtime,
    TaskResult,
    _candidate_result,
    _clone_observed,
    _compare,
    _load_candidate,
)
from serving_native.workloads import get_workload


TASKS = ("dsa_flashmla_kv_decode_m16", "dsa_flashmla_kv_decode_m32")


def _capture(fn: Callable[[], TaskResult]) -> tuple[torch.cuda.CUDAGraph, TaskResult]:
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = fn()
    graph.replay()
    torch.cuda.synchronize()
    return graph, captured


def _one(graph: torch.cuda.CUDAGraph) -> float:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    graph.replay()
    end.record()
    end.synchronize()
    return float(start.elapsed_time(end))


def _paired_graph_times(
    reference_graph: torch.cuda.CUDAGraph,
    candidate_graph: torch.cuda.CUDAGraph,
    repeat: int,
) -> dict[str, Any]:
    reference: list[float] = []
    candidate: list[float] = []
    pairs: list[dict[str, Any]] = []
    for index in range(repeat):
        if index % 2 == 0:
            order = ["reference", "candidate"]
            reference_ms = _one(reference_graph)
            candidate_ms = _one(candidate_graph)
        else:
            order = ["candidate", "reference"]
            candidate_ms = _one(candidate_graph)
            reference_ms = _one(reference_graph)
        reference.append(reference_ms)
        candidate.append(candidate_ms)
        pairs.append(
            {
                "pair": index,
                "order": order,
                "reference_ms": reference_ms,
                "candidate_ms": candidate_ms,
                "speedup": reference_ms / candidate_ms,
            }
        )
    ratios = [row["speedup"] for row in pairs]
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
        "passes_3pct_median_gate": statistics.median(ratios) >= 1.03,
        "repeat": repeat,
        "paired_samples": pairs,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--repeat", type=int, default=100)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    candidate_module = _load_candidate(args.candidate)
    assert candidate_module is not None
    runtime = Runtime(get_workload(args.task))
    try:
        inputs = runtime.build_inputs()
        reference_fn = lambda: runtime.reference(inputs)
        candidate_fn = lambda: _candidate_result(candidate_module, inputs, runtime)

        reference_eager = reference_fn()
        candidate_eager = candidate_fn()
        torch.cuda.synchronize(runtime.device)
        _compare(
            TaskResult(_clone_observed(reference_eager.observed)),
            candidate_eager,
            family="dsa_flashmla_kv",
        )

        reference_graph, reference_captured = _capture(reference_fn)
        candidate_graph, candidate_captured = _capture(candidate_fn)
        reference_before_mutation = TaskResult(
            _clone_observed(reference_captured.observed)
        )

        # Mutate both live inputs while preserving the reserved first page and
        # the page_table_1 view used by the actual backend method.
        inputs["query"].neg_()
        first_live_slot = runtime.workload.params["page_size"]
        live_slot_count = (
            runtime.workload.params["batch"]
            * runtime.workload.params["context"]
        )
        inputs["indices"].sub_(first_live_slot).add_(64).remainder_(
            live_slot_count
        ).add_(first_live_slot)

        reference_graph.replay()
        candidate_graph.replay()
        torch.cuda.synchronize(runtime.device)
        reference_replay = TaskResult(_clone_observed(reference_captured.observed))
        candidate_replay = TaskResult(_clone_observed(candidate_captured.observed))
        _compare(reference_replay, candidate_replay, family="dsa_flashmla_kv")

        # Fresh eager calls after mutation catch stale capture-time values and
        # prove the replay output still matches both implementations.
        eager_after_mutation = reference_fn()
        candidate_eager_after_mutation = candidate_fn()
        torch.cuda.synchronize(runtime.device)
        _compare(eager_after_mutation, reference_replay, family="dsa_flashmla_kv")
        _compare(
            eager_after_mutation,
            candidate_eager_after_mutation,
            family="dsa_flashmla_kv",
        )
        mutation_change = float(
            (
                reference_before_mutation.observed.float()
                - reference_replay.observed.float()
            )
            .abs()
            .max()
            .item()
        )
        if mutation_change == 0.0:
            raise AssertionError("CUDA graph replay returned capture-time output")

        timing = _paired_graph_times(
            reference_graph, candidate_graph, args.repeat
        )
        delta = (
            reference_replay.observed.float()
            - candidate_replay.observed.float()
        ).abs()
        candidate_evidence = getattr(candidate_module, "candidate_evidence", None)
        result = {
            "schema_version": 1,
            "task": args.task,
            "candidate": str(Path(args.candidate).expanduser().resolve()),
            "correctness": "pass",
            "fresh_input_replay": "pass",
            "max_abs_diff": float(delta.max().item()),
            "input_mutation_max_output_change": mutation_change,
            "output_shape": list(reference_replay.observed.shape),
            "output_dtype": str(reference_replay.observed.dtype),
            "timing": timing,
            "candidate_evidence": (
                candidate_evidence() if callable(candidate_evidence) else None
            ),
            "environment": {
                "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "SGLANG_ROOT": os.environ.get("SGLANG_ROOT"),
                "SGLANG_GLM52_OPT": os.environ.get("SGLANG_GLM52_OPT"),
            },
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        rendered = json.dumps(result, indent=2, sort_keys=True)
        args.output.write_text(rendered + "\n")
        print(rendered)
        return 0
    finally:
        runtime.close()


if __name__ == "__main__":
    raise SystemExit(main())
