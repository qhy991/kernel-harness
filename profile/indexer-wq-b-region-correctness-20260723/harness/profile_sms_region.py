#!/usr/bin/env python3
"""Profile one stock or SM-limited wq_b fused-indexer execution."""

from __future__ import annotations

import argparse
import json
import os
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
)
from serving_native.workloads import get_workload  # noqa: E402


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


def profile(task: str, num_sms: int, which: str, execution: str) -> dict:
    import torch

    runtime = Runtime(get_workload(task))
    try:
        inputs = runtime.build_inputs()
        region = runtime._indexer_region
        assert region is not None
        region.candidate_wq.quant_method = _SmsLimitedMethod(
            region.stock_wq.quant_method, num_sms
        )

        runtime.prepare_inputs(inputs, cache_poison=0x5A)
        reference_snapshot = _snapshot(runtime, runtime.reference(inputs))
        runtime.prepare_inputs(inputs, cache_poison=0xC3)
        candidate_snapshot = _snapshot(
            runtime,
            runtime.indexer_fused_prepare_store(inputs, candidate_wq=True),
        )
        _compare(reference_snapshot, candidate_snapshot)

        selected = (
            lambda: runtime.reference(inputs)
            if which == "reference"
            else runtime.indexer_fused_prepare_store(
                inputs, candidate_wq=True
            )
        )

        if execution == "graph":
            runtime.prepare_inputs(inputs, cache_poison=0x96)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                graph_result = selected()
            for _ in range(20):
                graph.replay()
            torch.cuda.synchronize(runtime.device)
            runtime.prepare_inputs(inputs, cache_poison=0x69)
            graph.replay()
            _compare(reference_snapshot, _snapshot(runtime, graph_result))

            torch.cuda.cudart().cudaProfilerStart()
            try:
                graph.replay()
                torch.cuda.synchronize(runtime.device)
            finally:
                torch.cuda.cudart().cudaProfilerStop()
        else:
            for _ in range(20):
                runtime.prepare_inputs(inputs)
                selected()
            torch.cuda.synchronize(runtime.device)

            runtime.prepare_inputs(inputs, cache_poison=0x69)
            torch.cuda.cudart().cudaProfilerStart()
            try:
                selected()
                torch.cuda.synchronize(runtime.device)
            finally:
                torch.cuda.cudart().cudaProfilerStop()

        return {
            "task": task,
            "num_sms": num_sms,
            "profiled": which,
            "execution": execution,
            "correctness": "passed eager and graph replay",
        }
    finally:
        runtime.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("task")
    parser.add_argument("--num-sms", type=int, required=True)
    parser.add_argument("--which", choices=("reference", "candidate"), required=True)
    parser.add_argument("--execution", choices=("eager", "graph"), required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            profile(args.task, args.num_sms, args.which, args.execution),
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
