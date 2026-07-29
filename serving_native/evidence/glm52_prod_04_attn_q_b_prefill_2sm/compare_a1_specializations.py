#!/usr/bin/env python3
"""Direct same-process Task 04 dynamic/NK/MNK DeepGEMM comparisons."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from serving_native.candidates import attn_q_b_prefill_deepgemm_dynamic as dynamic
from serving_native.candidates import attn_q_b_prefill_deepgemm_mnk as mnk
from serving_native.candidates import attn_q_b_prefill_deepgemm_nk as nk
from serving_native.contract_v2 import (
    clock_sample,
    collect_hardware_provenance,
    file_artifact,
    git_repository,
    latency_summary,
    profile_cuda_callable,
    utc_now,
)
from serving_native.runner import Runtime, TaskResult, _clone_result, _compare
from serving_native.workloads import as_dict, get_workload

VARIANTS = {"dynamic": dynamic, "nk": nk, "mnk": mnk}
COMPARISONS = (("dynamic", "nk"), ("dynamic", "mnk"), ("nk", "mnk"))


def invoke(runtime: Runtime, inputs, module):
    runtime.prepare_inputs(inputs)
    value = module.run(inputs, runtime)
    result = value if isinstance(value, TaskResult) else TaskResult(value)
    runtime.torch.cuda.synchronize(runtime.device)
    return result


def time_one(runtime: Runtime, inputs, module) -> tuple[float, float]:
    runtime.prepare_inputs(inputs)
    runtime.torch.cuda.synchronize(runtime.device)
    host_start = time.perf_counter_ns()
    start = runtime.torch.cuda.Event(enable_timing=True)
    end = runtime.torch.cuda.Event(enable_timing=True)
    start.record()
    module.run(inputs, runtime)
    end.record()
    host_end = time.perf_counter_ns()
    end.synchronize()
    return float(start.elapsed_time(end)), (host_end - host_start) / 1000.0


def order_for(series_index: int, pair_index: int) -> str:
    start = "AB" if series_index % 2 == 0 else "BA"
    if pair_index % 2 == 0:
        return start
    return "BA" if start == "AB" else "AB"


def measure_comparison(
    runtime: Runtime,
    inputs,
    left_name: str,
    right_name: str,
    warmup: int,
    repeat: int,
    series_count: int,
):
    modules = {
        "reference": VARIANTS[left_name],
        "candidate": VARIANTS[right_name],
    }
    series = []
    for series_index in range(series_count):
        for pair_index in range(warmup):
            order = order_for(series_index, pair_index)
            names = (
                ("reference", "candidate")
                if order == "AB"
                else ("candidate", "reference")
            )
            for name in names:
                invoke(runtime, inputs, modules[name])

        raw = []
        device_values = {"reference": [], "candidate": []}
        host_values = {"reference": [], "candidate": []}
        for pair_index in range(repeat):
            order = order_for(series_index, pair_index)
            names = (
                ("reference", "candidate")
                if order == "AB"
                else ("candidate", "reference")
            )
            for position, name in enumerate(names):
                device_ms, host_us = time_one(
                    runtime,
                    inputs,
                    modules[name],
                )
                device_values[name].append(device_ms)
                host_values[name].append(host_us)
                raw.append(
                    {
                        "sequence": len(raw),
                        "pair_index": pair_index,
                        "position": position,
                        "order": order,
                        "implementation": name,
                        "label": "A" if name == "reference" else "B",
                        "latency_ms": device_ms,
                        "host_submission_us": host_us,
                    }
                )
        series.append(
            {
                "series_id": (
                    f"{left_name}-vs-{right_name}:series-{series_index + 1:02d}"
                ),
                "series_index": series_index,
                "start_order": "AB" if series_index % 2 == 0 else "BA",
                "warmup_pairs": warmup,
                "repeat": repeat,
                "raw_ordered_samples": raw,
                "paired_speedups": [
                    left / right
                    for left, right in zip(
                        device_values["reference"],
                        device_values["candidate"],
                        strict=True,
                    )
                ],
                "reference": latency_summary(device_values["reference"]),
                "candidate": latency_summary(device_values["candidate"]),
                "host_submission_us": {
                    name: {
                        "median": statistics.median(values),
                        "minimum": min(values),
                        "p95": sorted(values)[
                            min(len(values) - 1, int(0.95 * len(values)))
                        ],
                    }
                    for name, values in host_values.items()
                },
            }
        )
    return {
        "left": left_name,
        "right": right_name,
        "ratio": f"{left_name}_latency/{right_name}_latency",
        "series": series,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=50)
    parser.add_argument("--series", type=int, default=3)
    args = parser.parse_args()
    if args.warmup < 3 or args.repeat < 50 or args.series < 3:
        parser.error("requires warmup>=3, repeat>=50, series>=3")

    workload = get_workload("linear_attn_q_b_prefill_m4096")
    runtime = Runtime(workload, "eager")
    runtime._active_inputs = None
    started = utc_now()
    try:
        inputs = runtime.build_inputs()
        runtime._active_inputs = inputs
        snapshots = {
            name: _clone_result(invoke(runtime, inputs, module))
            for name, module in VARIANTS.items()
        }
        _compare(snapshots["dynamic"], snapshots["nk"])
        _compare(snapshots["dynamic"], snapshots["mnk"])
        for index in range(5):
            names = tuple(VARIANTS)
            if index % 2:
                names = tuple(reversed(names))
            for name in names:
                invoke(runtime, inputs, VARIANTS[name])

        clock_samples = [clock_sample()]
        comparisons = [
            measure_comparison(
                runtime,
                inputs,
                left,
                right,
                args.warmup,
                args.repeat,
                args.series,
            )
            for left, right in COMPARISONS
        ]
        profiles = {
            name: profile_cuda_callable(
                runtime.torch,
                lambda module=module: invoke(runtime, inputs, module),
            )
            for name, module in VARIANTS.items()
        }
        clock_samples.append(clock_sample())
        document = {
            "schema_version": 1,
            "kind": "Task 04 direct same-process A1 specialization comparison",
            "started_utc": started,
            "finished_utc": utc_now(),
            "command": sys.argv,
            "workload": as_dict(workload),
            "correctness": {
                "dynamic_vs_nk": "pass",
                "dynamic_vs_mnk": "pass",
                "fresh_production_packed_inputs": True,
            },
            "comparisons": comparisons,
            "profiles": profiles,
            "provenance": {
                "artifacts": [
                    file_artifact("comparison", Path(__file__).resolve()),
                    *[
                        file_artifact(name, Path(module.__file__).resolve())
                        for name, module in VARIANTS.items()
                    ],
                ],
                "repositories": {
                    "kernel_harness": git_repository(REPO_ROOT),
                    "sglang": git_repository(
                        Path(os.environ["SGLANG_ROOT"]).resolve()
                    ),
                },
                "hardware": collect_hardware_provenance(
                    runtime.torch, runtime.device
                ),
                "clock_samples": clock_samples,
            },
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
        return 0
    finally:
        runtime.close()


if __name__ == "__main__":
    raise SystemExit(main())
