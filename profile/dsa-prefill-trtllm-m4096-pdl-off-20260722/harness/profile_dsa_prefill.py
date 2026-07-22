#!/usr/bin/env python3
"""Isolate the reached GLM-5.2 TRT-LLM DSA prefill launch for profiling."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
from typing import Any

import torch

from serving_native.runner import Runtime
from dsa_prefill_pdl_off_measured import run as candidate_run
from serving_native.workloads import as_dict, get_workload


WORKLOAD_NAME = "dsa_trtllm_prefill_m4096_ctx32768"
NVTX_RANGE = "dsa-prefill-trtllm-m4096-pdl-off"


def _tensor_metadata(value: Any) -> dict[str, Any]:
    if not torch.is_tensor(value):
        return {"type": type(value).__name__, "value": value}
    return {
        "shape": list(value.shape),
        "stride": list(value.stride()),
        "dtype": str(value.dtype),
        "device": str(value.device),
        "contiguous": value.is_contiguous(),
        "data_ptr_alignment_128": value.data_ptr() % 128,
        "bytes": value.numel() * value.element_size(),
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--trace-output", type=Path)
    args = parser.parse_args()
    if args.warmup < 0 or args.iterations < 1:
        parser.error("--warmup must be non-negative and --iterations must be positive")

    workload = get_workload(WORKLOAD_NAME)
    runtime = Runtime(workload)
    try:
        inputs = runtime.build_inputs()
        for _ in range(args.warmup):
            candidate_run(inputs, runtime)
        torch.cuda.synchronize(runtime.device)

        sglang_backend = (
            Path(os.environ["SGLANG_ROOT"])
            / "python/sglang/srt/layers/attention/dsa_backend.py"
        ).resolve()
        trace = {
            "trace_kind": "exact_rank_local_library_call",
            "production_reachability": {
                "model_class": "GlmMoeDsaForCausalLM",
                "backend": "trtllm",
                "source_symbol": workload.source_symbol,
                "prefill_dispatch": "DeepseekSparseAttnBackend.forward_extend -> _forward_trtllm(is_prefill=True)",
                "eight_rank_serving_trace": "not_collected",
            },
            "workload": as_dict(workload),
            "inputs": {key: _tensor_metadata(value) for key, value in inputs.items()},
            "runtime": {
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "logical_device": runtime.local_rank,
                "device_name": torch.cuda.get_device_name(runtime.device),
                "compute_capability": list(torch.cuda.get_device_capability(runtime.device)),
                "stream": int(torch.cuda.current_stream(runtime.device).cuda_stream),
                "is_current_stream_capturing": torch.cuda.is_current_stream_capturing(),
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "flashinfer-python": _package_version("flashinfer-python"),
                "sgl-kernel": _package_version("sglang-kernel"),
                "sglang": _package_version("sglang"),
                "dsa_backend": str(sglang_backend),
                "dsa_backend_sha256": _sha256(sglang_backend),
            },
            "profile": {
                "variant": "enable_pdl=False",
                "nvtx_range": NVTX_RANGE,
                "warmup": args.warmup,
                "iterations": args.iterations,
            },
        }
        if args.trace_output:
            args.trace_output.parent.mkdir(parents=True, exist_ok=True)
            args.trace_output.write_text(json.dumps(trace, indent=2, sort_keys=True) + "\n")
        print(json.dumps(trace, sort_keys=True))

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        torch.cuda.nvtx.range_push(NVTX_RANGE)
        start.record()
        for _ in range(args.iterations):
            candidate_run(inputs, runtime)
        end.record()
        torch.cuda.nvtx.range_pop()
        end.synchronize()
        print(
            json.dumps(
                {
                    "profiled_iterations": args.iterations,
                    "event_total_ms": start.elapsed_time(end),
                },
                sort_keys=True,
            )
        )
    finally:
        runtime.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
