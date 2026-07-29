#!/usr/bin/env python3
"""Same-process A1 compiled-N/K versus A3 128-CTA source comparison."""

from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from serving_native.candidates import fused_qkv_a_prefill_a3_launch128 as a3
from serving_native.candidates import fused_qkv_a_prefill_direct_nk as a1
from serving_native.contract_v2 import (
    PERFORMANCE_THRESHOLD,
    clock_sample,
    collect_hardware_provenance,
    collect_import_provenance,
    file_artifact,
    git_repository,
    latency_summary,
    profile_cuda_callable,
    runtime_state_delta,
    runtime_state_snapshot,
    utc_now,
)
from serving_native.runner import (
    Runtime,
    TaskResult,
    _clone_result,
    _compare,
    _four_estimator_gate_passes,
    _performance_estimates,
    _series_order,
)
from serving_native.workloads import as_dict, get_workload

ALLOWED_TASKS = (
    "linear_fused_qkv_a_prefill_m4096",
    "linear_fused_qkv_a_fp8_linear_apply_prefill_m4096",
    "linear_fused_qkv_a_projection_split_two_rmsnorm_prefill_m4096",
)


def _task_result(value):
    return value if isinstance(value, TaskResult) else TaskResult(value)


def _invoke(runtime, inputs, module):
    runtime.prepare_inputs(inputs)
    value = _task_result(module.run(inputs, runtime))
    runtime.torch.cuda.synchronize(runtime.device)
    return value


def _time_one(runtime, inputs, module):
    runtime.prepare_inputs(inputs)
    start = runtime.torch.cuda.Event(enable_timing=True)
    end = runtime.torch.cuda.Event(enable_timing=True)
    start.record()
    module.run(inputs, runtime)
    end.record()
    end.synchronize()
    return float(start.elapsed_time(end))


def _measure_series(runtime, inputs, series_index, warmup, repeat, artifacts):
    modules = {"reference": a1, "candidate": a3}
    start_order = "AB" if series_index % 2 == 0 else "BA"
    before = runtime_state_snapshot(artifacts)
    for pair_index in range(warmup):
        order = _series_order(start_order, pair_index)
        names = (
            ("reference", "candidate")
            if order == "AB"
            else ("candidate", "reference")
        )
        for name in names:
            _invoke(runtime, inputs, modules[name])

    raw_samples = []
    a1_values = []
    a3_values = []
    for pair_index in range(repeat):
        order = _series_order(start_order, pair_index)
        names = (
            ("reference", "candidate")
            if order == "AB"
            else ("candidate", "reference")
        )
        for position, name in enumerate(names):
            latency_ms = _time_one(runtime, inputs, modules[name])
            raw_samples.append(
                {
                    "sequence": len(raw_samples),
                    "pair_index": pair_index,
                    "position": position,
                    "order": order,
                    "implementation": name,
                    "label": "A" if name == "reference" else "B",
                    "latency_ms": latency_ms,
                }
            )
            (a1_values if name == "reference" else a3_values).append(latency_ms)
    after = runtime_state_snapshot(artifacts)
    estimates = _performance_estimates(raw_samples)
    return {
        "series_index": series_index,
        "start_order": start_order,
        "warmup_pairs": warmup,
        "repeat": repeat,
        "raw_ordered_samples": raw_samples,
        "a1_compiled_nk": latency_summary(a1_values),
        "a3_launch128": latency_summary(a3_values),
        "a1_over_a3_speedup_estimates": estimates,
        "a3_beats_a1_by_3pct": _four_estimator_gate_passes(estimates),
        "runtime_state": runtime_state_delta(
            before,
            after,
            phase=f"comparison-series-{series_index + 1}",
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=ALLOWED_TASKS)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=50)
    parser.add_argument("--series", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.warmup < 3 or args.repeat < 50 or args.series < 3:
        parser.error("Task02 comparison requires warmup>=3, repeat>=50, series>=3")

    started = utc_now()
    workload = get_workload(args.task)
    runtime = Runtime(workload, "eager")
    runtime._active_inputs = None
    artifacts = [
        Path(__file__).resolve(),
        Path(a1.__file__).resolve(),
        Path(a3.__file__).resolve(),
        Path(
            __import__(
                "serving_native.candidates.task02_private_deep_gemm",
                fromlist=["__file__"],
            ).__file__
        ).resolve(),
    ]
    try:
        inputs = runtime.build_inputs()
        runtime._active_inputs = inputs
        a1_result = _clone_result(_invoke(runtime, inputs, a1))
        a3_result = _clone_result(_invoke(runtime, inputs, a3))
        _compare(a1_result, a3_result, exact=True)

        for index in range(max(3, args.warmup)):
            modules = (a1, a3) if index % 2 == 0 else (a3, a1)
            for module in modules:
                _invoke(runtime, inputs, module)
        _time_one(runtime, inputs, a1)
        _time_one(runtime, inputs, a3)

        clock_samples = [clock_sample()]
        series = [
            _measure_series(
                runtime,
                inputs,
                series_index,
                args.warmup,
                args.repeat,
                artifacts,
            )
            for series_index in range(args.series)
        ]
        profiles = {
            "a1_compiled_nk": profile_cuda_callable(
                runtime.torch,
                lambda: _invoke(runtime, inputs, a1),
            ),
            "a3_launch128": profile_cuda_callable(
                runtime.torch,
                lambda: _invoke(runtime, inputs, a3),
            ),
        }
        clock_samples.append(clock_sample())
        document = {
            "schema": "task02_a1_a3_comparison_v1",
            "comparison_id": uuid.uuid4().hex,
            "started_utc": started,
            "finished_utc": utc_now(),
            "command": sys.argv,
            "workload": as_dict(workload),
            "labels": {
                "A": a1.CANDIDATE_IDENTITY,
                "B": a3.CANDIDATE_IDENTITY,
                "ratio": "A1 latency / A3 latency; values >1 favor A3",
            },
            "correctness": {
                "bitwise_a1_a3": True,
                "fresh_production_packed_inputs": True,
            },
            "threshold": PERFORMANCE_THRESHOLD,
            "series": series,
            "aggregate": {
                "all_series_a3_beats_a1_by_3pct": all(
                    item["a3_beats_a1_by_3pct"] for item in series
                ),
                "series_count": len(series),
                "pairs_per_series": args.repeat,
            },
            "profiles": profiles,
            "provenance": {
                "artifacts": [
                    file_artifact("comparison_runner", artifacts[0]),
                    file_artifact("a1_candidate", artifacts[1]),
                    file_artifact("a3_candidate", artifacts[2]),
                    file_artifact("private_builder", artifacts[3]),
                ],
                "imports": collect_import_provenance(__name__),
                "repositories": {
                    "kernel_harness": git_repository(REPO_ROOT),
                    "sglang": git_repository(
                        Path(os.environ["SGLANG_ROOT"]).resolve()
                    ),
                },
                "hardware": collect_hardware_provenance(
                    runtime.torch,
                    runtime.device,
                ),
                "clock_samples": clock_samples,
                "cache_paths": {
                    name: os.environ.get(name)
                    for name in (
                        "DG_JIT_CACHE_DIR",
                        "SGLANG_DG_CACHE_DIR",
                        "TASK02_PRIVATE_DEEPGEMM_ROOT",
                        "TRITON_CACHE_DIR",
                        "TORCH_EXTENSIONS_DIR",
                    )
                },
                "a3_private_configuration": a3.CANDIDATE_CONFIGURATION,
            },
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
        print(json.dumps(document["aggregate"], sort_keys=True))
        return 0
    finally:
        runtime.close()


if __name__ == "__main__":
    raise SystemExit(main())
