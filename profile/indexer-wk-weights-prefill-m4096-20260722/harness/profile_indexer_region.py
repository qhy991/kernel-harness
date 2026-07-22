#!/usr/bin/env python3
"""Profile the source-exact, production-shaped GLM-5.2 indexer region."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import torch

from serving_native.runner import (
    Runtime,
    _candidate_result,
    _compare,
    _correctness_snapshot,
    _load_candidate,
)
from serving_native.workloads import as_dict, get_workload


WORKLOAD = "indexer_fused_prepare_store_prefill_m4096_eager_dual_stream"


def tensor_metadata(value: Any) -> dict[str, Any]:
    if not torch.is_tensor(value):
        return {"type": type(value).__name__}
    return {
        "shape": list(value.shape),
        "stride": list(value.stride()),
        "dtype": str(value.dtype),
        "contiguous": value.is_contiguous(),
        "bytes": value.numel() * value.element_size(),
        "alignment_128": value.data_ptr() % 128,
    }


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--trace-output", type=Path, required=True)
    parser.add_argument("--cuda-profiler-api", action="store_true")
    args = parser.parse_args()
    module = _load_candidate(args.candidate)
    tag = "candidate" if module is not None else "stock"
    nvtx_range = f"indexer-fused-prefill-m4096-eager-dual-{tag}"

    workload = get_workload(WORKLOAD)
    runtime = Runtime(workload)
    try:
        inputs = runtime.build_inputs()
        reference_snapshot = _correctness_snapshot(
            runtime, inputs, lambda: runtime.reference(inputs)
        )
        reference_second_poison = _correctness_snapshot(
            runtime,
            inputs,
            lambda: runtime.reference(inputs),
            cache_poison=0x5A,
        )
        _compare(reference_snapshot, reference_second_poison)
        if module is not None:
            for poison in (0x3C, 0xC3):
                candidate_snapshot = _correctness_snapshot(
                    runtime,
                    inputs,
                    lambda: _candidate_result(module, inputs, runtime),
                    cache_poison=poison,
                )
                _compare(reference_snapshot, candidate_snapshot)

        def call():
            if module is None:
                return runtime.reference(inputs)
            return _candidate_result(module, inputs, runtime)

        for _ in range(args.warmup):
            runtime.prepare_inputs(inputs)
            call()
        torch.cuda.synchronize(runtime.device)

        current_stream = torch.cuda.current_stream(runtime.device)
        alt_stream = runtime._indexer_region_common["alt_stream"]
        source = (
            Path(os.environ["SGLANG_ROOT"])
            / "python/sglang/srt/layers/attention/dsa/dsa_indexer.py"
        ).resolve()
        runner_source = Path(__file__).resolve().parents[3] / "serving_native/runner.py"
        workloads_source = (
            Path(__file__).resolve().parents[3] / "serving_native/workloads.py"
        )
        candidate_source = None
        if args.candidate is not None:
            candidate_source = Path(args.candidate).resolve()
            if candidate_source.is_dir():
                candidate_source = candidate_source / "candidate.py"
        candidate_record = None
        if module is not None:
            assert candidate_source is not None
            candidate_record = {
                "path": str(candidate_source),
                "sha256": sha256(candidate_source),
                "metadata": getattr(module, "CANDIDATE_METADATA", None),
            }
        trace = {
            "trace_kind": "production_shaped_unbound_symbol_reconstruction",
            "full_model_request_trace": (
                "corrected TP4 dummy-weight diagnostic pending; TP8 acceptance "
                "requires eight GPUs"
            ),
            "workload": as_dict(workload),
            "production_mapping": {
                "model": "GlmMoeDsaForCausalLM",
                "symbol": "Indexer._fused_q_prepare_and_store",
                "mode": "eager_dual_stream",
                "executed_topology": "world_size=1 rank-local reconstruction",
                "shape_mapping": (
                    "local M4096 target derived from balanced TP8/DP8/EP8"
                ),
                "source": str(source),
                "source_sha256": sha256(source),
                "model_config_revision": (
                    "nvidia/GLM-5.2-NVFP4@"
                    "aec724e8c7b8ee9db3b48c01c320f63f9cdaf8aa"
                ),
                "construction_scope": (
                    "real unbound Indexer method, ReplicatedLinear wrappers, "
                    "ForwardContext and page-64 cache; not a full model module"
                ),
            },
            "inputs": {key: tensor_metadata(value) for key, value in inputs.items()},
            "source_provenance": {
                "profile_helper_path": str(Path(__file__).resolve()),
                "profile_helper_sha256": sha256(Path(__file__).resolve()),
                "runner_path": str(runner_source),
                "runner_sha256": sha256(runner_source),
                "workloads_path": str(workloads_source),
                "workloads_sha256": sha256(workloads_source),
            },
            "streams": {
                "current": int(current_stream.cuda_stream),
                "alternate": int(alt_stream.cuda_stream),
                "distinct": int(current_stream.cuda_stream) != int(alt_stream.cuda_stream),
            },
            "candidate": candidate_record,
            "profile": {
                "nvtx_range": nvtx_range,
                "warmup": args.warmup,
                "iterations": args.iterations,
            },
        }
        args.trace_output.parent.mkdir(parents=True, exist_ok=True)
        args.trace_output.write_text(json.dumps(trace, indent=2, sort_keys=True) + "\n")

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        runtime.prepare_inputs(inputs)
        if args.cuda_profiler_api:
            torch.cuda.cudart().cudaProfilerStart()
        torch.cuda.nvtx.range_push(nvtx_range)
        start.record()
        last = None
        for _ in range(args.iterations):
            last = call()
        end.record()
        torch.cuda.nvtx.range_pop()
        end.synchronize()
        if args.cuda_profiler_api:
            torch.cuda.cudart().cudaProfilerStop()
        assert last is not None
        cache = last.observed["index_k_cache"]
        result = {
            "event_total_ms": start.elapsed_time(end),
            "iterations": args.iterations,
            "cache_bytes_equal_default_poison_value_after_write": int(
                cache.eq(0xA5).sum().item()
            ),
            "cache_write_coverage_gate": "dual-poison byte-exact replay",
            "outputs": {
                key: tensor_metadata(value) for key, value in last.observed.items()
            },
        }
        post_inputs = runtime.build_fresh_correctness_inputs()
        post_reference_snapshot = _correctness_snapshot(
            runtime, post_inputs, lambda: runtime.reference(post_inputs)
        )
        post_reference_second_poison = _correctness_snapshot(
            runtime,
            post_inputs,
            lambda: runtime.reference(post_inputs),
            cache_poison=0x5A,
        )
        _compare(post_reference_snapshot, post_reference_second_poison)
        trace["correctness"] = {
            "pre_timing_reference_dual_poison": "pass",
            "post_timing_fresh_seed_generation": "pass",
            "post_timing_reference_dual_poison": "pass",
        }
        if module is not None:
            for poison in (0x3C, 0xC3):
                post_candidate = _correctness_snapshot(
                    runtime,
                    post_inputs,
                    lambda: _candidate_result(module, post_inputs, runtime),
                    cache_poison=poison,
                )
                _compare(post_reference_snapshot, post_candidate)
            trace["correctness"].update(
                {
                    "pre_timing_candidate_dual_poison": "pass",
                    "post_timing_candidate_dual_poison": "pass",
                }
            )
        args.trace_output.write_text(
            json.dumps(trace, indent=2, sort_keys=True) + "\n"
        )
        print(json.dumps(result, sort_keys=True))
    finally:
        runtime.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
