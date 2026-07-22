#!/usr/bin/env python3
"""Profile the complete checkpoint-free DSA backend-class region."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from serving_native.runner import Runtime
from serving_native.workloads import get_workload


WORKLOAD_NAME = "dsa_backend_prefill_m4096_ctx32768_fixture"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.warmup < 0 or args.iterations < 1:
        parser.error("warmup must be non-negative and iterations must be positive")

    runtime = Runtime(get_workload(WORKLOAD_NAME))
    try:
        inputs = runtime.build_inputs()
        run_once = lambda: inputs["fixture"].run(inputs)
        observed = run_once()
        torch.cuda.synchronize(runtime.device)
        if observed.dtype != torch.bfloat16 or tuple(observed.shape) != (4096, 1, 64, 512):
            raise RuntimeError("unexpected DSA backend output ABI")
        for _ in range(args.warmup):
            run_once()
        torch.cuda.synchronize(runtime.device)

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        nvtx_range = "glm52-dsa-backend-prefill-m4096-region"
        torch.cuda.nvtx.range_push(nvtx_range)
        start.record()
        for _ in range(args.iterations):
            run_once()
        end.record()
        torch.cuda.nvtx.range_pop()
        end.synchronize()
        total_ms = float(start.elapsed_time(end))
        result = {
            "schema_version": 1,
            "workload": WORKLOAD_NAME,
            "scope": "checkpoint-free DeepseekSparseAttnBackend.forward_extend region",
            "nvtx_range": nvtx_range,
            "warmup": args.warmup,
            "iterations": args.iterations,
            "event_total_ms": total_ms,
            "event_mean_ms": total_ms / args.iterations,
            "output_shape": list(observed.shape),
            "output_dtype": str(observed.dtype),
            "capturing": torch.cuda.is_current_stream_capturing(),
            "stream": int(torch.cuda.current_stream(runtime.device).cuda_stream),
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        print(json.dumps(result, sort_keys=True), flush=True)
    finally:
        runtime.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
