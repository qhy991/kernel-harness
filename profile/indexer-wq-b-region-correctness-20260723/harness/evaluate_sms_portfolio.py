#!/usr/bin/env python3
"""Measure numerically identical DeepGEMM SM budgets in the fused indexer region."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path
from typing import Any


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
    _measure_paired,
)
from serving_native.workloads import get_workload  # noqa: E402


SMS_BUDGETS = (32, 48, 64, 80, 96, 112, 128, 144)


class _SmsLimitedMethod:
    def __init__(self, stock_method, num_sms: int):
        self.stock_method = stock_method
        self.num_sms = num_sms

    def apply(self, layer, x, bias=None):
        from sglang.srt.layers.deep_gemm_wrapper.entrypoint import (
            configure_deep_gemm_num_sms,
        )

        with configure_deep_gemm_num_sms(self.num_sms):
            return self.stock_method.apply(layer, x, bias)


def _snapshot(runtime: Runtime, value: TaskResult) -> TaskResult:
    runtime.torch.cuda.synchronize(runtime.device)
    return TaskResult(_clone_observed(value.observed))


def _measure_graph(runtime: Runtime, graph) -> float:
    start = runtime.torch.cuda.Event(enable_timing=True)
    end = runtime.torch.cuda.Event(enable_timing=True)
    start.record()
    graph.replay()
    end.record()
    end.synchronize()
    return float(start.elapsed_time(end))


def _measure_paired_graphs(
    runtime: Runtime, reference_graph, candidate_graph, repeat: int
) -> tuple[list[float], list[float]]:
    reference_values = []
    candidate_values = []
    for index in range(repeat):
        if index % 2 == 0:
            reference_value = _measure_graph(runtime, reference_graph)
            candidate_value = _measure_graph(runtime, candidate_graph)
        else:
            candidate_value = _measure_graph(runtime, candidate_graph)
            reference_value = _measure_graph(runtime, reference_graph)
        reference_values.append(reference_value)
        candidate_values.append(candidate_value)
    return reference_values, candidate_values


def _distribution(
    reference_values: list[float], candidate_values: list[float]
) -> dict[str, Any]:
    ratios = [
        reference / candidate
        for reference, candidate in zip(reference_values, candidate_values)
    ]
    ordered = sorted(ratios)
    return {
        "reference_samples_ms": reference_values,
        "candidate_samples_ms": candidate_values,
        "paired_speedups": ratios,
        "reference_median_ms": statistics.median(reference_values),
        "candidate_median_ms": statistics.median(candidate_values),
        "paired_p10_speedup": ordered[int(0.1 * (len(ordered) - 1))],
        "paired_p50_speedup": statistics.median(ratios),
        "paired_p90_speedup": ordered[int(0.9 * (len(ordered) - 1))],
    }


def evaluate_task(task: str, repeat: int) -> dict[str, Any]:
    import torch

    runtime = Runtime(get_workload(task))
    try:
        inputs = runtime.build_inputs()
        region = runtime._indexer_region
        assert region is not None
        stock_method = region.stock_wq.quant_method

        runtime.prepare_inputs(inputs, cache_poison=0x5A)
        reference_snapshot = _snapshot(
            runtime, runtime.reference(inputs)
        )

        runtime.prepare_inputs(inputs, cache_poison=0x69)
        reference_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(reference_graph):
            reference_graph_result = runtime.reference(inputs)
        for _ in range(20):
            reference_graph.replay()
        torch.cuda.synchronize(runtime.device)

        rows = []
        for num_sms in SMS_BUDGETS:
            region.candidate_wq.quant_method = _SmsLimitedMethod(
                stock_method, num_sms
            )
            try:
                runtime.prepare_inputs(inputs, cache_poison=0xC3)
                candidate_snapshot = _snapshot(
                    runtime,
                    runtime.indexer_fused_prepare_store(
                        inputs, candidate_wq=True
                    ),
                )
                _compare(reference_snapshot, candidate_snapshot)

                runtime.prepare_inputs(inputs, cache_poison=0x96)
                candidate_graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(candidate_graph):
                    candidate_graph_result = (
                        runtime.indexer_fused_prepare_store(
                            inputs, candidate_wq=True
                        )
                    )
                for _ in range(20):
                    candidate_graph.replay()
                torch.cuda.synchronize(runtime.device)
                runtime.prepare_inputs(inputs, cache_poison=0xA5)
                candidate_graph.replay()
                _compare(
                    reference_snapshot,
                    _snapshot(runtime, candidate_graph_result),
                )
                runtime.prepare_inputs(inputs, cache_poison=0x3C)
                reference_graph.replay()
                _compare(
                    reference_snapshot,
                    _snapshot(runtime, reference_graph_result),
                )

                graph_ref, graph_cand = _measure_paired_graphs(
                    runtime, reference_graph, candidate_graph, repeat
                )
                eager_ref, eager_cand = _measure_paired(
                    runtime,
                    inputs,
                    lambda: runtime.reference(inputs),
                    lambda: runtime.indexer_fused_prepare_store(
                        inputs, candidate_wq=True
                    ),
                    warmup=10,
                    repeat=repeat,
                )
                rows.append(
                    {
                        "num_sms": num_sms,
                        "status": "passed",
                        "correctness": (
                            "passed eager and CUDA-graph replay with "
                            "alternating cache poison"
                        ),
                        "graph_replay": _distribution(
                            graph_ref, graph_cand
                        ),
                        "eager_dual_stream": _distribution(
                            eager_ref, eager_cand
                        ),
                    }
                )
            except Exception as exc:
                rows.append(
                    {
                        "num_sms": num_sms,
                        "status": "failed",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
        return {
            "task": task,
            "stock_num_sms": 148,
            "repeat": repeat,
            "rows": rows,
        }
    finally:
        runtime.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", type=int, default=50)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    payload = {
        "experiment": "stock_deepgemm_indexer_wq_b_sm_budget",
        "hypothesis": (
            "Limit the alternate-stream wq_b persistent grid so the concurrent "
            "BF16 wk_weights_proj retains SM capacity without changing math."
        ),
        "tasks": [
            evaluate_task(
                "indexer_fused_prepare_store_fp8_decode_m16_eager_dual_stream",
                args.repeat,
            ),
            evaluate_task(
                "indexer_fused_prepare_store_fp8_decode_m32_eager_dual_stream",
                args.repeat,
            ),
        ],
    }
    rendered = json.dumps(payload, indent=2, sort_keys=True)
    print(rendered, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
