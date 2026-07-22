#!/usr/bin/env python3
"""Profile one stock or source-overlay GLM-5.2 DSA prefill leaf variant."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch

from serving_native.runner import (
    Runtime,
    TaskResult,
    _candidate_result,
    _clone_observed,
    _compare,
    _load_candidate,
)
from serving_native.workloads import as_dict, get_workload


DEFAULT_WORKLOAD_NAME = "dsa_trtllm_prefill_m4096_ctx32768"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("stock", "q16", "q32"), required=True)
    parser.add_argument("--workload", default=DEFAULT_WORKLOAD_NAME)
    parser.add_argument("--candidate")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=25)
    parser.add_argument("--trace-output", type=Path)
    args = parser.parse_args()
    if args.variant == "stock" and args.candidate is not None:
        parser.error("stock profiling must not load a candidate")
    if args.variant != "stock" and args.candidate is None:
        parser.error("source-overlay profiling requires --candidate")
    if args.warmup < 0 or args.iterations < 1:
        parser.error("warmup must be non-negative and iterations must be positive")

    candidate = _load_candidate(args.candidate)
    workload = get_workload(args.workload)
    runtime = Runtime(workload)
    try:
        inputs = runtime.build_inputs()
        reference = runtime.reference(inputs)
        torch.cuda.synchronize(runtime.device)
        reference_snapshot = TaskResult(_clone_observed(reference.observed))

        if candidate is None:
            run_once = lambda: runtime.reference(inputs)
            custom_library = None
        else:
            candidate_once = _candidate_result(candidate, inputs, runtime)
            torch.cuda.synchronize(runtime.device)
            _compare(reference_snapshot, candidate_once)
            run_once = lambda: _candidate_result(candidate, inputs, runtime)
            custom_library = getattr(candidate, "CUSTOM_LIBRARY_PATH", None)

        for _ in range(args.warmup):
            run_once()
        torch.cuda.synchronize(runtime.device)

        backend_path = (
            Path(os.environ["SGLANG_ROOT"])
            / "python/sglang/srt/layers/attention/dsa_backend.py"
        ).resolve()
        trace = {
            "trace_kind": "exact_rank_local_flashinfer_leaf",
            "scope": (
                "direct FlashInfer TRTLLM-gen leaf; not a full DeepseekSparseAttnBackend "
                "or live-request trace"
            ),
            "variant": args.variant,
            "workload": as_dict(workload),
            "candidate": str(Path(args.candidate).resolve()) if args.candidate else None,
            "custom_library": custom_library,
            "runtime": {
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "device_name": torch.cuda.get_device_name(runtime.device),
                "compute_capability": list(torch.cuda.get_device_capability(runtime.device)),
                "sm_count": torch.cuda.get_device_properties(runtime.device).multi_processor_count,
                "stream": int(torch.cuda.current_stream(runtime.device).cuda_stream),
                "capturing": torch.cuda.is_current_stream_capturing(),
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "dsa_backend": str(backend_path),
                "dsa_backend_sha256": _sha256(backend_path),
            },
            "profile": {
                "nvtx_range": f"dsa-prefill-trtllm-m4096-{args.variant}",
                "warmup": args.warmup,
                "iterations": args.iterations,
            },
        }
        if args.trace_output:
            args.trace_output.parent.mkdir(parents=True, exist_ok=True)
            args.trace_output.write_text(json.dumps(trace, indent=2, sort_keys=True) + "\n")
        print(json.dumps(trace, sort_keys=True), flush=True)

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        torch.cuda.nvtx.range_push(trace["profile"]["nvtx_range"])
        start.record()
        for _ in range(args.iterations):
            run_once()
        end.record()
        torch.cuda.nvtx.range_pop()
        end.synchronize()
        print(
            json.dumps(
                {
                    "variant": args.variant,
                    "profiled_iterations": args.iterations,
                    "event_total_ms": start.elapsed_time(end),
                },
                sort_keys=True,
            ),
            flush=True,
        )
    finally:
        runtime.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
