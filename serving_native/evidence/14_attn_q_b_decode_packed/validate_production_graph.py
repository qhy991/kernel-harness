#!/usr/bin/env python3
"""Validate the packed q_b replacement through Fp8LinearMethod and CUDA Graphs."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path
from types import SimpleNamespace


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[round((len(ordered) - 1) * fraction)]


def summarize(values: list[float]) -> dict[str, float]:
    return {
        "median_us": statistics.median(values),
        "p10_us": percentile(values, 0.10),
        "p90_us": percentile(values, 0.90),
        "minimum_us": min(values),
        "maximum_us": max(values),
    }


def close_stats(reference, candidate) -> dict[str, float | bool]:
    import torch

    delta = (reference.float() - candidate.float()).abs()
    return {
        "allclose_rtol_2e-2_atol_2e-2": bool(
            torch.allclose(reference, candidate, rtol=2e-2, atol=2e-2)
        ),
        "max_abs_diff": float(delta.max().item()),
        "mean_abs_diff": float(delta.mean().item()),
    }


def time_calls(torch, stock_call, candidate_call, repeat: int):
    stock_us: list[float] = []
    candidate_us: list[float] = []
    host_stock_us: list[float] = []
    host_candidate_us: list[float] = []
    for index in range(repeat):
        order = (("stock", stock_call), ("candidate", candidate_call))
        if index % 2:
            order = tuple(reversed(order))
        for name, call in order:
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            host_begin = time.perf_counter_ns()
            begin.record()
            call()
            end.record()
            end.synchronize()
            host_us = (time.perf_counter_ns() - host_begin) / 1_000
            device_us = begin.elapsed_time(end) * 1_000
            if name == "stock":
                stock_us.append(device_us)
                host_stock_us.append(host_us)
            else:
                candidate_us.append(device_us)
                host_candidate_us.append(host_us)
    stock = summarize(stock_us)
    candidate = summarize(candidate_us)
    return {
        "stock_device": stock,
        "candidate_device": candidate,
        "stock_host_synchronized": summarize(host_stock_us),
        "candidate_host_synchronized": summarize(host_candidate_us),
        "median_speedup": stock["median_us"] / candidate["median_us"],
        "repeat": repeat,
        "ordering": "AB/BA alternating",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--repeat", type=int, default=100)
    args = parser.parse_args()

    import torch

    from serving_native.runner import Runtime
    from serving_native.workloads import get_workload
    from sglang.srt.layers.glm52_opt import config, dispatch
    from sglang.srt.layers.glm52_opt.context import set_forward_mode
    from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    os.environ["SGLANG_GLM52_OPT_PROFILE"] = "serving_safe"
    os.environ["SGLANG_GLM52_OPT_OPS"] = "q_b_proj"
    os.environ["SGLANG_GLM52_OPT_M_BUCKETS"] = "q_b_proj:16|32"
    config.load_manifest.cache_clear()

    rows = []
    for m in (16, 32):
        runtime = Runtime(get_workload(f"linear_attn_q_b_decode_m{m}"))
        try:
            inputs = runtime.build_inputs()
            layer = SimpleNamespace(
                weight=inputs["weight_fp8"],
                weight_scale_inv=inputs["weight_scale"],
                prefix="model.layers.0.self_attn.q_b_proj",
            )
            method = Fp8LinearMethod(
                Fp8Config(
                    is_checkpoint_fp8_serialized=True,
                    activation_scheme="dynamic",
                    weight_block_size=[128, 128],
                )
            )
            # Fp8LinearMethod's production caller supplies BF16.  The method
            # dynamically quantizes it to the packed int32 UE8M0 leaf ABI.
            caller_input = torch.randn(
                (m, inputs["weight_fp8"].shape[1]),
                device=runtime.device,
                dtype=torch.bfloat16,
                generator=runtime._generator(400 + m),
            )
            set_forward_mode(ForwardMode.DECODE, m=m)

            def stock_call():
                os.environ["SGLANG_GLM52_OPT"] = "0"
                return method.apply(layer, caller_input)

            def candidate_call():
                os.environ["SGLANG_GLM52_OPT"] = "1"
                return method.apply(layer, caller_input)

            for _ in range(10):
                stock_call()
                candidate_call()
            torch.cuda.synchronize()
            eager_stock = stock_call().clone()
            eager_candidate = candidate_call().clone()
            torch.cuda.synchronize()
            eager_correctness = close_stats(eager_stock, eager_candidate)

            eager_timing = time_calls(
                torch, stock_call, candidate_call, repeat=args.repeat
            )

            # Capture each route independently. Environment checks happen only
            # during capture; replay contains the exact selected device path.
            stock_stream = torch.cuda.Stream()
            candidate_stream = torch.cuda.Stream()
            stock_stream.wait_stream(torch.cuda.current_stream())
            candidate_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stock_stream):
                stock_call()
            with torch.cuda.stream(candidate_stream):
                candidate_call()
            torch.cuda.synchronize()

            stock_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(stock_graph, stream=stock_stream):
                stock_graph_out = stock_call()
            candidate_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(candidate_graph, stream=candidate_stream):
                candidate_graph_out = candidate_call()
            stock_graph.replay()
            candidate_graph.replay()
            torch.cuda.synchronize()
            graph_correctness = close_stats(
                stock_graph_out.clone(), candidate_graph_out.clone()
            )
            graph_timing = time_calls(
                torch, stock_graph.replay, candidate_graph.replay, repeat=args.repeat
            )

            # Explicit selective-fallback proof: M32 is disabled and must
            # resolve to the stock path immediately.
            fallback = None
            if m == 32:
                before = dict(dispatch._MISS_COUNTS)
                os.environ["SGLANG_GLM52_OPT"] = "1"
                os.environ["SGLANG_GLM52_OPT_M_BUCKETS"] = "q_b_proj:16"
                fallback_out = method.apply(layer, caller_input)
                torch.cuda.synchronize()
                after = dict(dispatch._MISS_COUNTS)
                fallback = {
                    "policy": "q_b_proj:16",
                    "correctness_vs_stock": close_stats(eager_stock, fallback_out),
                    "miss_delta": {
                        key: value - before.get(key, 0)
                        for key, value in after.items()
                        if value != before.get(key, 0)
                    },
                }
                os.environ["SGLANG_GLM52_OPT_M_BUCKETS"] = "q_b_proj:16|32"

            rows.append(
                {
                    "m": m,
                    "abi": {
                        "caller_shape": list(caller_input.shape),
                        "caller_dtype": str(caller_input.dtype),
                        "x_shape": list(inputs["x_fp8"].shape),
                        "x_scale_shape": list(inputs["x_scale"].shape),
                        "x_scale_stride": list(inputs["x_scale"].stride()),
                        "x_scale_dtype": str(inputs["x_scale"].dtype),
                        "weight_shape": list(inputs["weight_fp8"].shape),
                        "weight_scale_shape": list(inputs["weight_scale"].shape),
                        "weight_scale_stride": list(inputs["weight_scale"].stride()),
                        "weight_scale_dtype": str(inputs["weight_scale"].dtype),
                    },
                    "eager_correctness": eager_correctness,
                    "eager_timing": eager_timing,
                    "graph_correctness": graph_correctness,
                    "graph_timing": graph_timing,
                    "streams": {
                        "default": int(torch.cuda.current_stream().cuda_stream),
                        "stock_capture": int(stock_stream.cuda_stream),
                        "candidate_capture": int(candidate_stream.cuda_stream),
                    },
                    "fallback": fallback,
                }
            )
        finally:
            set_forward_mode(None, m=None)
            runtime.close()

    result = {
        "schema_version": 1,
        "kind": "production Fp8LinearMethod packed ABI and CUDA Graph validation",
        "environment": {
            "device": torch.cuda.get_device_name(0),
            "capability": list(torch.cuda.get_device_capability(0)),
            "logical_device": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "profile": os.environ["SGLANG_GLM52_OPT_PROFILE"],
            "ops": os.environ["SGLANG_GLM52_OPT_OPS"],
            "buckets": "q_b_proj:16|32",
            "variant": os.environ.get("SGLANG_GLM52_DEEPGEMM_VARIANT"),
            "overlay_manifest": os.environ.get(
                "SGLANG_GLM52_DEEPGEMM_MANIFEST"
            ),
        },
        "hits": dict(dispatch._HIT_COUNTS),
        "misses": dict(dispatch._MISS_COUNTS),
        "buckets": rows,
    }
    if not all(
        row["eager_correctness"]["allclose_rtol_2e-2_atol_2e-2"]
        and row["graph_correctness"]["allclose_rtol_2e-2_atol_2e-2"]
        for row in rows
    ):
        raise RuntimeError("production-path correctness check failed")
    Path(args.output).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
