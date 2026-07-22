#!/usr/bin/env python3
"""Capture two implementations and collect alternating CUDA-graph replays."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import statistics
import sys
from pathlib import Path


KH_ROOT = Path(__file__).resolve().parents[3]
EXPECTED_SGLANG_ROOT = Path(
    "/home/qinhaiyan/glm52-goal-runs/04-dsa_decode_score_path/sglang"
).resolve()
if Path(os.environ.get("SGLANG_ROOT", "")).resolve() != EXPECTED_SGLANG_ROOT:
    raise RuntimeError(f"SGLANG_ROOT must be {EXPECTED_SGLANG_ROOT}")
sys.path.insert(0, str(KH_ROOT))

from serving_native.runner import Runtime, TaskResult, _clone_observed, _compare  # noqa: E402
from serving_native.workloads import get_workload  # noqa: E402


TASKS = ("dsa_flashmla_kv_decode_m16", "dsa_flashmla_kv_decode_m32")


def load_candidate(path: Path):
    spec = importlib.util.spec_from_file_location("goal04_graph_candidate", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def as_result(value) -> TaskResult:
    return value if isinstance(value, TaskResult) else TaskResult(value)


def capture(torch, fn):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = fn()
    graph.replay()
    torch.cuda.synchronize()
    return graph, as_result(result)


def quantiles(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    size = len(ordered)
    return {
        "min": ordered[0],
        "p10": ordered[min(size - 1, int(0.1 * size))],
        "p50": statistics.median(ordered),
        "p90": ordered[min(size - 1, max(0, int(0.9 * size) - 1))],
        "p95": ordered[min(size - 1, max(0, int(0.95 * size) - 1))],
        "max": ordered[-1],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=100)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output_path = args.output.resolve()
    if output_path.exists():
        raise RuntimeError(f"refusing to overwrite graph evidence: {output_path}")

    candidate = load_candidate(args.candidate.resolve())
    runtime = Runtime(get_workload(args.task))
    torch = runtime.torch
    try:
        inputs = runtime.build_inputs()
        reference_eager = runtime.reference(inputs)
        candidate_eager = as_result(candidate.run(inputs, runtime))
        torch.cuda.synchronize(runtime.device)
        _compare(TaskResult(_clone_observed(reference_eager.observed)), candidate_eager)

        reference_graph, reference_captured = capture(
            torch, lambda: runtime.reference(inputs)
        )
        candidate_graph, candidate_captured = capture(
            torch, lambda: as_result(candidate.run(inputs, runtime))
        )
        before_mutation = _clone_observed(reference_captured.observed)

        # Make graph inputs observably different. Reordering sparse indices is
        # mathematically neutral, so shift every physical token within its own
        # request span and amplify Q enough to survive BF16 output rounding.
        params = runtime.workload.params
        inputs["q"].mul_(-32.0)
        sequence_bases = params["page_size"] + (
            torch.arange(params["batch"], device=runtime.device, dtype=torch.int64)
            * params["context"]
        )
        sequence_bases = sequence_bases.view(-1, 1, 1)
        shifted_indices = (
            (inputs["indices"].to(torch.int64) - sequence_bases + 17)
            % params["context"]
        ) + sequence_bases
        inputs["indices"].copy_(shifted_indices.to(torch.int32))
        reference_graph.replay()
        candidate_graph.replay()
        torch.cuda.synchronize(runtime.device)
        reference_replay = TaskResult(_clone_observed(reference_captured.observed))
        candidate_replay = TaskResult(_clone_observed(candidate_captured.observed))
        _compare(reference_replay, candidate_replay)
        mutation_change = float(
            (before_mutation.float() - reference_replay.observed.float()).abs().max().item()
        )
        if mutation_change == 0.0:
            raise AssertionError("CUDA graph replay returned stale capture-time output")

        def one(graph) -> float:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            graph.replay()
            end.record()
            end.synchronize()
            return float(start.elapsed_time(end))

        reference_ms: list[float] = []
        candidate_ms: list[float] = []
        pairs: list[dict[str, object]] = []
        for index in range(args.repeat):
            if index % 2 == 0:
                order = ["reference", "candidate"]
                ref = one(reference_graph)
                cand = one(candidate_graph)
            else:
                order = ["candidate", "reference"]
                cand = one(candidate_graph)
                ref = one(reference_graph)
            reference_ms.append(ref)
            candidate_ms.append(cand)
            pairs.append(
                {
                    "pair": index,
                    "order": order,
                    "reference_ms": ref,
                    "candidate_ms": cand,
                    "speedup": ref / cand,
                }
            )
        speedups = [ref / cand for ref, cand in zip(reference_ms, candidate_ms)]
        result = {
            "task": args.task,
            "candidate": str(args.candidate.resolve()),
            "correctness": "pass",
            "output_shape": list(reference_replay.observed.shape),
            "output_dtype": str(reference_replay.observed.dtype),
            "max_abs_diff": float(
                (reference_replay.observed.float() - candidate_replay.observed.float())
                .abs()
                .max()
                .item()
            ),
            "input_mutation_max_output_change": mutation_change,
            "reference_ms": reference_ms,
            "candidate_ms": candidate_ms,
            "reference_summary_ms": quantiles(reference_ms),
            "candidate_summary_ms": quantiles(candidate_ms),
            "speedup_summary": quantiles(speedups),
            "passes_3pct_median_gate": statistics.median(speedups) >= 1.03,
            "pairs": pairs,
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    finally:
        runtime.close()


if __name__ == "__main__":
    raise SystemExit(main())
