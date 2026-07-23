#!/usr/bin/env python3
"""Paired CUDA-graph validation for the local W13->SwiGLU/quant->W2 region."""

from __future__ import annotations

import argparse
import json
import os
import statistics
from pathlib import Path

import torch

from serving_native.candidates import (
    moe_w13_deepgemm_overlay,
    moe_w13_deepgemm_overlay_region,
)
from serving_native.runner import Runtime, TaskResult, _clone_observed, _compare
from serving_native.workloads import get_workload


def _summary(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    return {
        "median_ms": statistics.median(values),
        "min_ms": min(values),
        "p95_ms": ordered[min(len(ordered) - 1, int(0.95 * len(ordered)) - 1)],
    }


def _time_graph(graph: torch.cuda.CUDAGraph) -> float:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    graph.replay()
    end.record()
    end.synchronize()
    return float(start.elapsed_time(end))


def _run_bucket(name: str, repeat: int, trials: int) -> dict:
    runtime = Runtime(get_workload(name))
    try:
        inputs = runtime.build_inputs()

        # Complete torch.compile and both DeepGEMM JIT paths before capture.
        for _ in range(3):
            runtime.reference(inputs)
        torch.cuda.synchronize(runtime.device)
        for _ in range(3):
            moe_w13_deepgemm_overlay_region.run(inputs, runtime)
        torch.cuda.synchronize(runtime.device)

        stock_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(stock_graph):
            stock_result = runtime.run_moe_compute_region(inputs)

        overlay_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(overlay_graph):
            overlay_result = runtime.run_moe_compute_region(
                inputs,
                w13_launcher=lambda current: moe_w13_deepgemm_overlay.launch(
                    current, runtime
                ),
            )

        stock_graph.replay()
        torch.cuda.synchronize(runtime.device)
        stock_snapshot = TaskResult(_clone_observed(stock_result.observed))
        overlay_graph.replay()
        torch.cuda.synchronize(runtime.device)
        _compare(stock_snapshot, overlay_result)

        for _ in range(10):
            stock_graph.replay()
            overlay_graph.replay()
        torch.cuda.synchronize(runtime.device)

        trial_records = []
        all_ratios = []
        for trial in range(trials):
            stock_values = []
            overlay_values = []
            for index in range(repeat):
                if (index + trial) % 2 == 0:
                    stock_values.append(_time_graph(stock_graph))
                    overlay_values.append(_time_graph(overlay_graph))
                else:
                    overlay_values.append(_time_graph(overlay_graph))
                    stock_values.append(_time_graph(stock_graph))
            ratios = [
                stock / overlay
                for stock, overlay in zip(stock_values, overlay_values)
            ]
            all_ratios.extend(ratios)
            ordered = sorted(ratios)
            trial_records.append(
                {
                    "trial": trial + 1,
                    "stock": _summary(stock_values),
                    "overlay": _summary(overlay_values),
                    "paired_median_speedup": statistics.median(ratios),
                    "paired_p10_speedup": ordered[int(0.1 * len(ordered))],
                    "paired_p90_speedup": ordered[
                        max(0, int(0.9 * len(ordered)) - 1)
                    ],
                    "passes_3pct_median_gate": statistics.median(ratios) >= 1.03,
                }
            )

        overlay_module = moe_w13_deepgemm_overlay._load_overlay()
        return {
            "workload": name,
            "execution_mode": "cuda_graph_replay",
            "timing_contract": "interleaved stock/overlay CUDA graphs",
            "repeat_per_trial": repeat,
            "trials": trial_records,
            "median_of_trial_speedups": statistics.median(
                record["paired_median_speedup"] for record in trial_records
            ),
            "overall_paired_median_speedup": statistics.median(all_ratios),
            "correctness": {
                "allclose_rtol_2e_2_atol_2e_2": True,
                "fresh_stock_replay_then_overlay_replay": True,
            },
            "imports": {
                "stock": str(Path(__import__("deep_gemm").__file__).resolve()),
                "overlay": str(Path(overlay_module.__file__).resolve()),
            },
            "scope": (
                "single-GPU compute region only; excludes DeepEP and cannot "
                "replace EP8/full-server acceptance"
            ),
        }
    finally:
        runtime.close()
        torch.cuda.empty_cache()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--repeat", type=int, default=100)
    parser.add_argument("--trials", type=int, default=3)
    args = parser.parse_args()
    payload = {
        "schema_version": 1,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "buckets": [
            _run_bucket("moe_compute_region_decode_m16", args.repeat, args.trials),
            _run_bucket("moe_compute_region_decode_m32", args.repeat, args.trials),
            _run_bucket(
                "moe_compute_region_decode_m16_current_source_m5",
                args.repeat,
                args.trials,
            ),
            _run_bucket(
                "moe_compute_region_decode_m32_current_source_m9",
                args.repeat,
                args.trials,
            ),
        ],
    }
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
