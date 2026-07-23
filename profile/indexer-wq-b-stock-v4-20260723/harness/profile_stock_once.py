#!/usr/bin/env python3
"""Launch one exact stock indexer wq_b GEMM inside an NVTX profile range."""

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

from serving_native.runner import Runtime
from serving_native.workloads import get_workload


def _tensor_metadata(inputs: dict[str, object]) -> dict[str, object]:
    import torch

    metadata: dict[str, object] = {}
    for name, value in inputs.items():
        if isinstance(value, torch.Tensor):
            metadata[name] = {
                "shape": list(value.shape),
                "stride": list(value.stride()),
                "dtype": str(value.dtype),
                "device": str(value.device),
            }
    return metadata


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "task",
        choices=(
            "linear_indexer_wq_b_decode_m16",
            "linear_indexer_wq_b_decode_m32",
        ),
    )
    args = parser.parse_args()

    workload = get_workload(args.task)
    runtime = Runtime(workload)
    try:
        inputs = runtime.build_inputs()
        runtime.prepare_inputs(inputs)
        runtime.reference(inputs)
        runtime.torch.cuda.synchronize(runtime.device)

        print(
            json.dumps(
                {
                    "workload": workload.name,
                    "inputs": _tensor_metadata(inputs),
                    "profile_range": "profile_indexer_wq_b",
                },
                indent=2,
                sort_keys=True,
            ),
            flush=True,
        )

        runtime.prepare_inputs(inputs)
        runtime.torch.cuda.nvtx.range_push("profile_indexer_wq_b")
        try:
            runtime.reference(inputs)
            runtime.torch.cuda.synchronize(runtime.device)
        finally:
            runtime.torch.cuda.nvtx.range_pop()
        return 0
    finally:
        runtime.close()


if __name__ == "__main__":
    raise SystemExit(main())
