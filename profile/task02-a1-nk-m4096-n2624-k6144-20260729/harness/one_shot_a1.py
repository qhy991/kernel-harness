#!/usr/bin/env python3
"""Launch the exact Task 02 A1 leaf once without a second CUPTI subscriber."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from serving_native.candidates import fused_qkv_a_prefill_direct_nk as a1
from serving_native.runner import Runtime
from serving_native.workloads import get_workload


def main() -> int:
    workload = get_workload("linear_fused_qkv_a_prefill_m4096")
    runtime = Runtime(workload, "eager")
    try:
        inputs = runtime.build_inputs()
        runtime._active_inputs = inputs
        metadata = {
            "candidate": a1.CANDIDATE_IDENTITY,
            "workload": workload.name,
            "shape": [4096, 2624, 6144],
            "x_dtype": str(inputs["x_fp8"].dtype),
            "x_scale_dtype": str(inputs["x_scale"].dtype),
            "x_scale_shape": list(inputs["x_scale"].shape),
            "x_scale_stride": list(inputs["x_scale"].stride()),
            "weight_dtype": str(inputs["weight_fp8"].dtype),
            "weight_scale_dtype": str(inputs["weight_scale"].dtype),
            "weight_scale_shape": list(inputs["weight_scale"].shape),
            "weight_scale_stride": list(inputs["weight_scale"].stride()),
            "block_size": list(inputs["block_size"]),
            "device": str(runtime.device),
        }
        print(json.dumps(metadata, sort_keys=True), flush=True)
        runtime.prepare_inputs(inputs)
        output = a1.run(inputs, runtime)
        runtime.torch.cuda.synchronize(runtime.device)
        if (
            tuple(output.shape) != (4096, 2624)
            or output.dtype != runtime.torch.bfloat16
            or not output.is_cuda
        ):
            raise RuntimeError("Task02 A1 one-shot output ABI mismatch")
        print(
            json.dumps(
                {
                    "output_dtype": str(output.dtype),
                    "output_shape": list(output.shape),
                    "output_stride": list(output.stride()),
                    "status": "completed",
                },
                sort_keys=True,
            ),
            flush=True,
        )
        return 0
    finally:
        runtime.close()


if __name__ == "__main__":
    raise SystemExit(main())
