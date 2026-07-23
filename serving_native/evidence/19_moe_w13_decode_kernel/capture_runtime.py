#!/usr/bin/env python3
"""Capture the production-ABI W13 runtime facts outside the timed benchmark."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch

from serving_native.runner import Runtime
from serving_native.workloads import get_workload


def _tensor_info(value: torch.Tensor) -> dict[str, object]:
    return {
        "shape": list(value.shape),
        "stride": list(value.stride()),
        "dtype": str(value.dtype),
        "device": str(value.device),
        "contiguous": value.is_contiguous(),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("workload")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    import deep_gemm
    import sglang

    workload = get_workload(args.workload)
    runtime = Runtime(workload)
    try:
        inputs = runtime.build_inputs()
        stream_before = torch.cuda.current_stream(runtime.device)
        result = runtime.reference(inputs)
        torch.cuda.synchronize(runtime.device)
        stream_after = torch.cuda.current_stream(runtime.device)

        properties = torch.cuda.get_device_properties(runtime.device)
        facts = {
            "workload": args.workload,
            "workload_params": workload.params,
            "source_symbol": workload.source_symbol,
            "execution_mode": "eager",
            "rank": runtime.rank,
            "world_size": runtime.world_size,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "gpu": {
                "name": properties.name,
                "major": properties.major,
                "minor": properties.minor,
                "multi_processor_count": properties.multi_processor_count,
                "total_memory": properties.total_memory,
            },
            "imports": {
                "sglang": str(Path(sglang.__file__).resolve()),
                "deep_gemm": str(Path(deep_gemm.__file__).resolve()),
                "deep_gemm_version": getattr(deep_gemm, "__version__", None),
            },
            "deep_gemm_runtime": {
                "num_sms": deep_gemm.get_num_sms(),
                "tc_util": deep_gemm.get_tc_util(),
                "pdl": deep_gemm.get_pdl(),
                "mk_alignment": deep_gemm.get_mk_alignment_for_contiguous_layout(),
                "jit_cache_dir": os.environ.get("DG_JIT_CACHE_DIR"),
            },
            "stream": {
                "before": int(stream_before.cuda_stream),
                "after": int(stream_after.cuda_stream),
                "same": stream_before == stream_after,
            },
            "masked_m": inputs["masked_m"].tolist(),
            "masked_m_sum": int(inputs["masked_m"].sum().item()),
            "masked_m_max": int(inputs["masked_m"].max().item()),
            "expected_m": inputs["expected_m"],
            "recipe_a": inputs.get("recipe_a"),
            "recipe_b": inputs.get("recipe_b"),
            "inputs": {
                name: _tensor_info(value)
                for name, value in inputs.items()
                if isinstance(value, torch.Tensor)
            },
            "valid_output_shapes": [list(value.shape) for value in result.observed],
        }
        output = Path(args.output).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(facts, indent=2, sort_keys=True) + "\n")
        print(json.dumps(facts, indent=2, sort_keys=True))
        return 0
    finally:
        runtime.close()


if __name__ == "__main__":
    raise SystemExit(main())
