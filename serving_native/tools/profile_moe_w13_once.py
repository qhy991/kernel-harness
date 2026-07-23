#!/usr/bin/env python3
"""Launch one selected W13 kernel after three same-arm warmups for NCU."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from serving_native.runner import Runtime
from serving_native.workloads import get_workload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task")
    parser.add_argument("--arm", choices=("stock", "direct"), default="stock")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    workload = get_workload(args.task)
    if workload.family != "moe_grouped_masked":
        raise RuntimeError("NCU harness requires an isolated grouped W13 task")

    runtime = Runtime(workload)
    torch = runtime.torch
    try:
        inputs = runtime.build_inputs()

        def launch():
            runtime.prepare_inputs(inputs)
            if args.arm == "stock":
                return runtime.reference(inputs)
            return runtime.run_w13_handoff(
                inputs, direct=True, out=inputs["out"]
            )

        for _ in range(3):
            launch()
            torch.cuda.synchronize(runtime.device)
        torch.cuda.nvtx.range_push(f"goal18/ncu/{args.arm}/{args.task}")
        result = launch()
        torch.cuda.nvtx.range_pop()
        torch.cuda.synchronize(runtime.device)

        valid_counts = result.state["valid_counts"]
        valid_abs_sum = float(
            sum(
                result.observed[expert, :count].float().abs().sum().item()
                for expert, count in enumerate(valid_counts)
            )
        )
        payload = {
            "schema_version": 1,
            "task": args.task,
            "arm": args.arm,
            "warmup_launches": 3,
            "profiled_launches": 1,
            "input_abi": runtime.input_abi(inputs),
            "deep_gemm_pdl": runtime.deep_gemm_pdl,
            "runtime_provenance": runtime.runtime_provenance(),
            "valid_abs_sum": valid_abs_sum,
        }
        output = Path(args.output).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0
    finally:
        runtime.close()


if __name__ == "__main__":
    raise SystemExit(main())
